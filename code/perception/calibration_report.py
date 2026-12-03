"""Report classwise OOF image-presence estimates from the validation-only calibration fit."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from calibration_models import EPS
from dataset_utils import write_csv
from validation_diagnostics import precision_recall, reliability

PRIMARY = ("30C", "40C", "DN_bleach")
SECONDARY = ("DN_wash", "hand_wash")
METHODS = ("raw", "prevalence", "logistic", "isotonic")
LABELS = dict(raw="Raw", prevalence="Fold prevalence", logistic="Logistic", isotonic="Isotonic")
COLORS = dict(raw="#3e4d5d", prevalence="#996500", logistic="#00736f", isotonic="#a03c69")
MARKERS = dict(raw="o", prevalence="s", logistic="^", isotonic="D")
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261203


def log_losses(y, p):
    bounded = np.clip(p, EPS, 1 - EPS)
    return np.where(y == 1, -np.log(bounded), -np.log1p(-bounded))


def evaluate(y, p):
    if not len(y):
        bins = [dict(bin_left=k / 10, bin_right=(k + 1) / 10, count=0, positive_count=0,
                     mean_score=None, observed_presence=None) for k in range(10)]
        empty = dict.fromkeys(("prevalence", "mean_probability", "brier", "log_loss", "ece", "presence_ap"))
        return empty, bins, []
    bins, ece, brier = reliability(y, p)
    curve, ap = precision_recall(y, p)
    return dict(prevalence=float(y.mean()), mean_probability=float(p.mean()), brier=brier,
                log_loss=float(log_losses(y, p).mean()), ece=ece, presence_ap=ap), bins, curve


def cluster_multiplicities(groups, replicates, seed):
    """Number of times each source group occurs in each draw of G groups."""
    return np.random.default_rng(seed).multinomial(groups, np.full(groups, 1 / groups), size=replicates)


def resampled_means(groups, multipliers, mask, values):
    """Resample full clusters, then compute the per-image mean within the stratum."""
    n = multipliers.shape[1]
    group_n = np.bincount(groups[mask], minlength=n)
    group_loss = np.bincount(groups[mask], weights=values[mask], minlength=n)
    draw_n = multipliers @ group_n
    totals = multipliers @ group_loss
    return np.divide(totals, draw_n, out=np.full(len(draw_n), np.nan), where=draw_n > 0)


def read_oof(path, selections):
    observations = defaultdict(dict)
    probabilities = defaultdict(lambda: defaultdict(dict))
    shared_groups = {}
    shared_images = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            name, image, group = row["class_name"], row["image_id"], row["allocation_group_id"]
            method = row["method"]
            fold, y, detected = (int(row[k]) for k in ("outer_fold", "y", "has_detection"))
            score, p = float(row["score"]), float(row["probability"])
            if name not in selections or method not in METHODS or not image.startswith("val/") or not group:
                raise ValueError("Unexpected class, method, split or empty group ID")
            expected_tier = "primary" if name in PRIMARY else "secondary"
            if (not 0 <= p <= 1 or not 0 <= score <= 1 or y not in (0, 1) or detected not in (0, 1)
                    or (not detected and score != 0) or (method == "raw" and p != score)
                    or row["tier"] != expected_tier):
                raise ValueError("Inconsistent label, detection, probability or class tier")
            obs = group, fold, y, detected, score
            if observations[name].setdefault(image, obs) != obs or image in probabilities[name][method]:
                raise ValueError("Inconsistent observation or duplicate image/class/method")
            if shared_groups.setdefault(group, fold) != fold or shared_images.setdefault(image, group) != group:
                raise ValueError("A source group crosses folds or an image belongs to multiple groups")
            probabilities[name][method][image] = p
    if set(observations) != set(PRIMARY + SECONDARY) or set(shared_groups.values()) != {0, 1, 2, 3}:
        raise ValueError("Incomplete class or fold coverage")
    classes = {}
    for name in PRIMARY + SECONDARY:
        images = sorted(observations[name])
        chosen = selections[name]["selected_method"]
        methods = probabilities[name]
        if set(images) != set(shared_images) or not {"raw", "prevalence", "logistic", chosen} <= methods.keys():
            raise ValueError(f"Incomplete assessment methods or validation images for {name}")
        if any(set(probs) != observations[name].keys() for probs in methods.values()):
            raise ValueError(f"Incomplete assessment rows for {name}")
        g, f, y, d, _ = zip(*(observations[name][i] for i in images))
        classes[name] = (np.array(g), np.array(f), np.array(y), np.array(d, bool),
                         {m: np.array([methods[m][i] for i in images]) for m in METHODS if m in methods})
    return classes


def support(y, groups):
    return dict(images=len(y), positives=int(y.sum()), groups=len(np.unique(groups)),
                positive_groups=len(np.unique(groups[y == 1])), negative_groups=len(np.unique(groups[y == 0])))


def interval_rows(base, group_index, weights, mask, y, predictions):
    rows = []
    for metric in ("brier", "log_loss"):
        raw_draws = None
        for method, p in predictions.items():
            loss = (p - y) ** 2 if metric == "brier" else log_losses(y, p)
            draws = resampled_means(group_index, weights, mask, loss)
            mean = float(loss[mask].mean()) if mask.any() else None
            if method == "raw":
                raw_draws, raw_mean = draws, mean
            for kind, replicates, estimate in (
                ("absolute", draws, mean),
                ("method_minus_raw", draws - raw_draws, mean - raw_mean if mean is not None else None)
            ):
                valid = replicates[np.isfinite(replicates)]
                bounds = np.quantile(valid, [.025, .975]) if len(valid) else (None, None)
                rows.append(dict(**base, method=method, metric=metric, contrast=kind, estimate=estimate,
                                 lower_95=bounds[0], upper_95=bounds[1], valid_replicates=len(valid),
                                 requested_replicates=len(draws), seed=BOOTSTRAP_SEED))
    return rows


def summarize(classes, selections):
    tables = {name: [] for name in ("calibration_class_summary", "calibration_cv_metrics", "missing_detection",
                                    "reliability_bins", "presence_pr", "group_bootstrap_intervals")}
    for name, (groups, folds, y, detected, predictions) in classes.items():
        group_names, index = np.unique(groups, return_inverse=True)
        weights = cluster_multiplicities(len(group_names), BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)
        tier = "primary" if name in PRIMARY else "secondary"
        for stratum, mask in (("all", np.ones(len(y), bool)), ("missing", ~detected), ("detected", detected)):
            base = dict(class_name=name, tier=tier, stratum=stratum)
            tables["group_bootstrap_intervals"].extend(interval_rows(base, index, weights, mask, y, predictions))
            for method, p in predictions.items():
                keys = dict(**base, method=method, selected=int(method == selections[name]["selected_method"]))
                metrics, bins, curve = evaluate(y[mask], p[mask])
                record = dict(**keys, **support(y[mask], groups[mask]), **metrics)
                if stratum == "all":
                    tables["calibration_class_summary"].append(record)
                    tables["presence_pr"].extend(dict(**keys, **item) for item in curve)
                elif stratum == "missing":
                    tables["missing_detection"].append(record)
                tables["reliability_bins"].extend(dict(**keys, **item) for item in bins)
                for f in sorted(np.unique(folds)):
                    subset = mask & (folds == f)
                    values, _, _ = evaluate(y[subset], p[subset])
                    tables["calibration_cv_metrics"].append(dict(**keys, outer_fold=f,
                                                                  **support(y[subset], groups[subset]), **values))
    return tables


def figures(directory, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = PRIMARY + SECONDARY
    summary = tables["calibration_class_summary"]
    methods = [m for m in METHODS if any(r["method"] == m for r in summary)]
    for kind in ("reliability", "presence_pr"):
        fig, axes = plt.subplots(2, 3, figsize=(11.3, 7.1), layout="constrained")
        for ax, name in zip(axes.flat, names):
            if kind == "reliability":
                ax.plot([0, 1], [0, 1], "--", lw=1, color="#999999")
            for m in methods:
                if kind == "reliability":
                    bins = [r for r in tables["reliability_bins"] if r["class_name"] == name
                            and r["method"] == m and r["stratum"] == "all" and r["count"] > 0]
                    if bins:
                        total = sum(b["count"] for b in bins)
                        ax.scatter([b["mean_score"] for b in bins], [b["observed_presence"] for b in bins],
                                   s=[16 + 145 * b["count"] / total for b in bins], marker=MARKERS[m],
                                   facecolor="none", edgecolor=COLORS[m], linewidth=1.3)
                else:
                    curve = [r for r in tables["presence_pr"] if r["class_name"] == name and r["method"] == m]
                    if curve and curve[0]["recall"] is not None:
                        ax.step([0] + [r["recall"] for r in curve], [1] + [r["precision"] for r in curve],
                                where="pre", color=COLORS[m], lw=1.45, alpha=.85)
            ax.set(title=name, xlim=(-.04, 1.04), ylim=(-.04, 1.04))
            ax.grid(alpha=.17)
            if kind == "reliability":
                ax.set(xlabel="Mean predicted presence", ylabel="Observed prevalence")
            else:
                ax.set(xlabel="Recall", ylabel="Precision")
        legend_ax = axes.flat[-1]
        legend_ax.set_axis_off()
        handles = [Line2D([], [], lw=0 if kind == "reliability" else 2, color=COLORS[m],
                          marker=MARKERS[m] if kind == "reliability" else None, markerfacecolor="none",
                          label=LABELS[m]) for m in methods]
        legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=11)
        title = ("Validation reliability • larger markers indicate greater bin support" if kind == "reliability"
                 else "Validation image-level precision and recall")
        fig.suptitle(title, fontsize=15, fontweight="medium")
        fig.savefig(directory / f"{kind}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.7), sharey=True, layout="constrained")
    intervals = tables["group_bootstrap_intervals"]
    for ax, metric, label in zip(axes, ("brier", "log_loss"), ("Brier score", "Binary log loss")):
        for j, m in enumerate(methods):
            rows = [r for r in intervals if r["contrast"] == "absolute" and r["metric"] == metric
                    and r["stratum"] == "all" and r["method"] == m]
            ys = [names.index(r["class_name"]) + (j - (len(methods)-1) / 2) * .14 for r in rows]
            ax.hlines(ys, [r["lower_95"] for r in rows], [r["upper_95"] for r in rows],
                      color=COLORS[m], linewidth=1.25)
            ax.scatter([r["estimate"] for r in rows], ys, s=33, marker=MARKERS[m], color=COLORS[m],
                       label=LABELS[m], zorder=3)
        ax.set(yticks=range(len(names)), yticklabels=names, xlabel=label, xlim=(0, None))
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Validation loss with 95% source-group bootstrap intervals", fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(methods), frameon=False)
    fig.savefig(directory / "proper_scores.png", dpi=160)
    plt.close(fig)


def findings(tables, selection):
    overall = tables["calibration_class_summary"]
    missing = tables["missing_detection"]
    intervals = tables["group_bootstrap_intervals"]
    selected = [r for r in overall if r["selected"]]
    first = selected[0]

    def bounds(name, method, metric):
        row = next(r for r in intervals if (r["class_name"], r["stratum"], r["method"], r["metric"], r["contrast"])
                   == (name, "all", method, metric, "method_minus_raw"))
        return f"{row['estimate']:+.4f} [{row['lower_95']:+.4f}, {row['upper_95']:+.4f}]"

    readiness = ("These estimates use the CPU validation export. CUDA parity remains pending and the "
                 "fitted calibrators are conditional." if selection["status"] == "cpu_conditional" else
                 "The calibration fit passed the recorded inference parity decision.")
    primary_improvements = []
    for s in selected:
        if s["tier"] == "primary":
            raw = next(r for r in overall if r["class_name"] == s["class_name"] and r["method"] == "raw")
            if s["brier"] < raw["brier"] and s["log_loss"] < raw["log_loss"]:
                primary_improvements.append(s["class_name"])
    result = ("The selected method reduced both proper scores for " + ", ".join(primary_improvements) + "."
              if primary_improvements else "No primary class showed a reduction in both proper scores.")
    lines = [
        "# Image-level symbol presence calibration", "",
        f"Each method was assessed on {first['images']:,} validation images from {first['groups']} source groups. "
        "Each image received one prediction from its held-out outer fold for each eligible class and method. "
        "The three primary symbols were specified before detector training. " + readiness, "", result, "",
        "## Probability estimates", "",
        "Lower Brier scores and log losses indicate better probability estimates. The intervals show the paired "
        "difference between the selected method and raw confidence, with negative values favoring the selected method.", "",
        "| Class | Selected method | Brier, raw → selected | Brier difference [95% interval] | "
        "Log loss, raw → selected | Log-loss difference [95% interval] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in selected:
        name, m = s["class_name"], s["method"]
        raw = next(r for r in overall if r["class_name"] == name and r["method"] == "raw")
        lines.append(f"| {name} | {LABELS[m]} | {raw['brier']:.4f} → {s['brier']:.4f} | {bounds(name,m,'brier')} | "
                     f"{raw['log_loss']:.4f} → {s['log_loss']:.4f} | {bounds(name,m,'log_loss')} |")
    deltas = [r for r in intervals if r["contrast"] == "method_minus_raw" and r["stratum"] == "all"
              and r["tier"] == "primary" and r["method"] == selection["classes"][r["class_name"]]["selected_method"]]
    spans_zero = [r["class_name"] for r in deltas if r["metric"] == "brier" and r["lower_95"] < 0 < r["upper_95"]]
    lower_loss = [r["class_name"] for r in deltas if r["metric"] == "log_loss" and r["upper_95"] < 0]
    if spans_zero:
        lines.extend(["", "The paired Brier intervals include zero for " + " and ".join(spans_zero) +
                      ", so the size and direction of these gains are uncertain across source groups."])
    if lower_loss:
        lines.extend(["", "The paired log-loss intervals fall below zero for " + ", ".join(lower_loss) + "."])
    for name in PRIMARY:
        choice = selection["classes"][name]
        if choice["selected_method"] == "prevalence":
            challenge = next(c for c in choice["challenges"] if c["challenger"] == "logistic")
            wins = challenge["folds_improving_both"]
            lines.extend(["", f"For {name}, the full-validation prevalence model gives every image the same probability. "
                          f"Logistic calibration improved both scores over {LABELS[challenge['incumbent']].lower()} "
                          f"in {wins} of four folds. Selection required three."])
    lines.extend(["", "## Reliability and ranking", "",
                  "| Class | Positive / negative groups | Observed prevalence | Mean score, raw → selected | "
                  "ECE, raw → selected | Presence AP, raw → selected |",
                  "|---|---:|---:|---:|---:|---:|"])
    for s in selected:
        raw = next(r for r in overall if r["class_name"] == s["class_name"] and r["method"] == "raw")
        lines.append(f"| {s['class_name']} | {s['positive_groups']} / {s['negative_groups']} | {s['prevalence']:.2%} | "
                     f"{raw['mean_probability']:.2%} → {s['mean_probability']:.2%} | "
                     f"{raw['ece']:.4f} → {s['ece']:.4f} | {raw['presence_ap']:.4f} → {s['presence_ap']:.4f} |")
    declined_ap = [s["class_name"] for s in selected if s["presence_ap"] < next(
        r["presence_ap"] for r in overall if r["class_name"] == s["class_name"] and r["method"] == "raw")]
    if declined_ap:
        lines.extend(["", "Pooled out-of-fold presence AP decreased for " + ", ".join(declined_ap) + "."])
    lines.extend(["", "AP uses a single threshold per distinct score, including tied zero scores. Fold-specific "
                  "calibrators can reorder observations across folds. Constant fold prevalence can also change the "
                  "pooled ranking. These AP estimates measure image-level symbol presence.", "",
                  "## Images with no retained detection", "",
                  "The raw proxy assigns zero to all of these rows. Their annotated positives quantify how often that "
                  "proxy misses a symbol. The selected probabilities below are means over the held-out folds.", "",
                  "| Class | Positive / missing images | Positive groups within subset | Observed prevalence | "
                  "Selected mean probability | Brier, raw → selected | Log loss, raw → selected |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for s in (r for r in missing if r["selected"]):
        raw = next(r for r in missing if r["class_name"] == s["class_name"] and r["method"] == "raw")
        lines.append(f"| {s['class_name']} | {s['positives']} / {s['images']} | {s['positive_groups']} | "
                     f"{s['prevalence']:.2%} | {s['mean_probability']:.2%} | "
                     f"{raw['brier']:.4f} → {s['brier']:.4f} | {raw['log_loss']:.4f} → {s['log_loss']:.4f} |")
    gap = max((s for s in missing if s["selected"]), key=lambda r: abs(r["mean_probability"] - r["prevalence"]))
    lines.extend(["", f"{gap['class_name']} had the largest gap after selection within the missing-detection subset. "
                  f"The model assigned {gap['mean_probability']:.1%} on average, while {gap['positives']} of "
                  f"{gap['images']} images ({gap['prevalence']:.1%}) contained the symbol. These rows came from "
                  f"{gap['groups']} source groups, including {gap['positive_groups']} with a positive image."])
    lines.extend(["", "## Interpretation and uncertainty", "",
                  f"- The target is annotated presence per validation image. All summary estimates weight images "
                  f"equally. Each of {BOOTSTRAP_REPLICATES:,} bootstrap draws samples {first['groups']} whole source "
                  f"groups with replacement (seed {BOOTSTRAP_SEED}). Every candidate uses the same draws. Percentile "
                  "intervals condition on the fitted out-of-fold predictions, so variation from refitting, fold assignment "
                  "and method selection falls outside their scope. Sparse positive or negative groups reduce interval stability.",
                  "- The validation partition also informed detector checkpoint selection. The same out-of-fold comparisons "
                  "guided calibrator selection, so selected-method performance may be optimistic. Held-out test performance "
                  "and downstream safety remain unassessed. The two washing symbols are secondary analyses. Rare temperature "
                  "and cycle symbols remain exploratory.",
                  "- Ten fixed, equal-width bins cover [0, 1]. Each lower edge is inclusive and 1 belongs to the final "
                  "bin. ECE weights absolute within-bin gaps by image count. The bin table includes empty bins. Small "
                  "bin counts limit interpretation of the reliability diagrams.",
                  f"- Binary log loss clips all methods to [{EPS:g}, {1-EPS:g}]. "
                  "Raw missed positives therefore contribute a large, clipping-dependent penalty. Brier and ECE use "
                  "the original values. CPU-to-CUDA transfer depends on the separate inference parity check.", "",
                  "The class summary includes each eligible candidate. Fold metrics cover all observations, missing "
                  "detections and retained detections. The interval table contains absolute Brier and log loss and "
                  "paired differences against raw for each stratum.", ""])
    return "\n".join(lines)


def run(analysis_dir, output_dir):
    selection = json.loads((analysis_dir / "calibration_selection.json").read_text())
    selections = selection["classes"]
    if selection["split"] != "val" or selection["status"] not in {"cpu_conditional", "frozen_ready"}:
        raise ValueError("Unknown validation fit status or assessment split")
    classes = read_oof(analysis_dir / "validation_calibrated_oof.csv", selections)
    tables = summarize(classes, selections)
    for row in tables["calibration_class_summary"]:
        candidates = selections[row["class_name"]]["candidates"]
        if set(candidates) != set(classes[row["class_name"]][-1]):
            raise ValueError("OOF methods disagree with method-selection record")
        recorded = candidates[row["method"]]["pooled"]
        if any(abs(row[k] - recorded[k]) > 1e-12 for k in ("brier", "log_loss")):
            raise ValueError("OOF probabilities disagree with method-selection scores")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as tmp:
        stage = Path(tmp)
        for name, rows in tables.items():
            write_csv(stage / f"{name}.csv", rows, list(rows[0]))
        (stage / "calibration_findings.md").write_text(findings(tables, selection), encoding="utf-8")
        figdir = stage / "calibration_figures"
        figdir.mkdir()
        figures(figdir, tables)
        outputs = list(stage.iterdir())
        if any((output_dir / file.name).exists() for file in outputs):
            raise FileExistsError("Report outputs already exist. Choose an empty --output-dir.")
        for file in outputs:
            file.rename(output_dir / file.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analysis-dir", type=Path, required=True, help="Validation OOF and selection directory")
    ap.add_argument("--output-dir", type=Path, help="Defaults to analysis directory")
    args = ap.parse_args()
    run(args.analysis_dir, args.output_dir or args.analysis_dir)
