"""Render validation summaries from checked image-class and object records."""
from collections import Counter
from math import ceil
from textwrap import fill


def select_classes(metrics):
    priority = ["30C", "40C", "50C", "60C", "70C", "95C", "DN_bleach", "DN_wash", "hand_wash"]
    by_name = {m["class_name"] for m in metrics}
    return [name for name in priority if name in by_name] or [m["class_name"] for m in metrics[:3]]


def figure_grid(plt, count):
    columns = min(3, count)
    rows = ceil(count / columns)
    fig, grid = plt.subplots(rows, columns, figsize=(4.1 * columns, 3.3 * rows + .4),
                             squeeze=False, layout="constrained")
    axes = list(grid.flat)
    for ax in axes[count:]:
        ax.set_axis_off()
    return fig, axes[:count]


def make_figures(destination, metrics, bins, curves, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    destination.mkdir()
    metrics_by_name = {m["class_name"]: m for m in metrics}
    labels = ["ALL (micro)", *selected]
    fig, axes = figure_grid(plt, len(labels))
    for ax, name in zip(axes, labels):
        rows = [r for r in bins if r["class_name"] == name and r["count"]]
        ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
        ax.scatter([r["mean_score"] for r in rows], [r["observed_presence"] for r in rows],
                   s=[15 + 400 * r["count"] / sum(t["count"] for t in rows) for r in rows],
                   color="#276987", edgecolors="white", linewidths=.5, zorder=3)
        ax.set(xlim=(-.045, 1.045), ylim=(-.045, 1.045), xlabel="Mean raw presence score",
               title=fill(name, 24, break_on_hyphens=False))
        ax.grid(alpha=.15)
        ax.set_ylabel("Observed fraction present")
    fig.suptitle("Validation reliability by score bin · point area increases with support")
    fig.savefig(destination / "reliability.png", dpi=160)
    plt.close(fig)

    if selected:
        fig, axes = figure_grid(plt, len(selected))
        for ax, name in zip(axes, selected):
            m = metrics_by_name[name]
            rows = [r for r in curves if r["class_name"] == name]
            if m["positives"]:
                recall = [0] + [r["recall"] for r in rows]
                precision = [1] + [r["precision"] for r in rows]
                ax.step(recall, precision, where="pre", color="#276987", label=f'AP {m["presence_ap"]:.3f}')
                ax.axhline(m["prevalence"], ls="--", color="#a26936", label="Prevalence")
                ax.legend(loc="upper right", fontsize=8)
            else:
                ax.text(.5, .5, "No positive images", ha="center")
            ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025), xlabel="Recall", title=fill(name, 24))
            ax.grid(alpha=.15)
            ax.set_ylabel("Precision")
    else:
        fig, ax = plt.subplots(layout="constrained")
        ax.text(.5, .5, "No positive validation classes", ha="center")
        ax.axis("off")
    fig.suptitle("Validation image-level presence · one step per distinct score")
    fig.savefig(destination / "presence_pr.png", dpi=160)
    plt.close(fig)

    pooled = [r for r in bins if r["class_name"] == "ALL (micro)"]
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    midpoints = [(r["bin_left"] + r["bin_right"]) / 2 for r in pooled]
    for present, name, color, offset in [(True, "Present", "#276987", -.018), (False, "Absent", "#c58846", .018)]:
        counts = [r["positive_count"] if present else r["count"] - r["positive_count"] for r in pooled]
        if sum(counts):
            ax.bar([x + offset for x in midpoints], [x / sum(counts) for x in counts], width=.036,
                   color=color, label=f"{name} (n={sum(counts):,})")
    ax.set(xlim=(0, 1), xlabel="Maximum retained class score", ylabel="Share within label category",
           title="Raw presence scores by annotated class presence")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    fig.savefig(destination / "score_distributions.png", dpi=160)
    plt.close(fig)


def write_report(out, metrics, bins, curves, pooled, groups, detail, meta):
    selected = select_classes(metrics)
    make_figures(out / "figures", metrics, bins, curves, selected)
    n = len(groups)
    n_pairs = len(metrics) * n
    positives = sum(m["positives"] for m in metrics)
    missed = sum(m["positives_without_detection"] for m in metrics)
    no_detection = sum(m["no_detection_images"] for m in metrics)
    match = meta["summary_counts"]
    args = meta["arguments"]
    few = sum(m["positive_groups"] < 5 for m in metrics)
    absent = sum(m["positives"] == 0 for m in metrics)
    high = sum(m["high_confidence_fp"] for m in metrics)
    low = sum(m["low_confidence_tp"] for m in metrics)
    high_reasons = Counter(row["reason"] for row in detail if row["high_confidence_fp"])
    examples = [f"{count:,} {reason.replace('_', ' ')}" for reason, count in high_reasons.most_common(3)]
    lines = [
        "# Validation uncertainty diagnostics", "",
        f"Across {n:,} validation images in {len(set(groups.values())):,} allocation groups, "
        f"{positives:,} of {n_pairs:,} image–class pairs ({pooled['prevalence']:.2%}) contain an annotated symbol. "
        f"{no_detection:,} pairs have no retained detection of that class, including {missed:,} annotated positive pairs.", "",
        f"Pooling every image–class pair gives a Brier score of {pooled['brier']:.4f} and a ten-bin expected calibration "
        f"error (ECE) of {pooled['ece']:.4f} for the raw scores. Frequent negatives can dominate these pooled values. "
        "The reliability plots compare average score with observed presence. Points below the diagonal indicate "
        "overconfidence within a bin. Bin counts include the zero assigned when no detection survives.", "",
        "## Selected classes", "",
        "The table covers the six temperature symbols, DN_bleach, DN_wash and hand_wash.", "",
        "| Symbol | Positive images | Positive groups | Negative groups | Prevalence | Mean score | Positive images without detection | High-score absent images | Presence AP | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        if m["class_name"] in selected:
            ap = "undefined" if m["presence_ap"] is None else f'{m["presence_ap"]:.3f}'
            lines.append(f"| {m['class_name']} | {m['positives']:,} | {m['positive_groups']:,} | {m['negative_groups']:,} | {m['prevalence']:.2%} | "
                         f"{m['mean_score']:.3f} | {m['positives_without_detection']:,} | {m['high_score_absent_images']:,} | {ap} | {m['ece']:.3f} | {m['brier']:.3f} |")
    lines.extend([
        "", f"{few} classes have fewer than five positive groups, including {absent} with no positive images. "
        "Presence AP uses a single threshold per tied score, including zero. AP is undefined with zero positive images. "
        "The horizontal line in each PR plot is the class prevalence.", "",
        "## Object matches", "",
        f"Class-aware matching at IoU ≥ {args['match_iou']:g} produced {match['tp']:,} TP, {match['fp']:,} FP and "
        f"{match['fn']:,} FN. Of these, {high:,} FP had confidence ≥ {args['high_conf']:g}, and {low:,} TP had confidence "
        f"≤ {args['low_conf']:g}. " + ("The most frequent high-confidence FP reasons were " + ", ".join(examples) + "."
                                        if examples else ""),
        "", "A class can be present in an image even when its box is missed or misplaced. An object FN has no detection score. "
        "The object error table identifies each FP, FN and low-confidence TP by image and object ID.", "",
        "## Interpretation", "",
        f"The per-class image score is the highest retained post-NMS box confidence, or zero for an empty class. "
        f"The export confidence floor was {args['conf']:g}, class-aware NMS IoU was {args['nms_iou']:g}, "
        f"and the image cap was {args['max_det']:,} detections. "
        f"{len(meta['max_det_reached_images']):,} validation images reached that cap. Suppressed candidates and raw logits "
        "are unavailable. A zero can accompany an undetected symbol. These scores carry no fitted probability interpretation.",
        "", "Reliability and PR summarize image-level class presence. Positive and negative group counts may overlap "
        "when images in one group disagree on presence. Related images share allocation groups, so image counts overstate "
        "independent support. Estimates in sparsely populated bins and classes are unstable. The same validation partition "
        "informed checkpoint selection, so these diagnostics are exploratory.", "",
    ])
    (out / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    return selected
