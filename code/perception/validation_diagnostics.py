"""Describe image-level class presence and localization errors on frozen validation exports."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dataset_utils import sha256_file, write_csv, write_json

from predict_detector import BASELINE_CHECKPOINT_SHA256 as OFFICIAL_CHECKPOINT, BASELINE_FREEZE_SHA256, BASELINE_SETTINGS
FROZEN_MANIFEST_SHA256 = "5f4edc86fbc09894b37bb3451e6a97be236451c1e1e78d8bb58d1cb81c0de27e"
VALIDATION_IMAGES = 1608
COUNT_FIELDS = ["ground_truth_count", "prediction_count", "tp", "fp", "fn"]
MATCH_FIELDS = ["image_id", "prediction_id", "gt_id", "status", "reason", "predicted_class_id",
                "true_class_id", "confidence", "iou"]
PAIR_FIELDS = ["image_id", "allocation_group_id", "class_id", "class_name", "y", "score",
               "ground_truth_count", "retained_detection_count", "has_detection"]


def read_rows(path, required):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not set(required).issubset(header):
            raise ValueError(f"{path.name} has missing or duplicate columns")
        for row in reader:
            if None in row or any(row[key] is None for key in required):
                raise ValueError(f"Malformed row in {path.name} at line {reader.line_num}")
            yield row


def official_classes():
    path = Path(__file__).resolve().parents[2] / "results/evaluation_label_freeze.json"
    if sha256_file(path) != BASELINE_FREEZE_SHA256:
        raise ValueError("Unexpected frozen-label manifest SHA-256")
    names = json.loads(path.read_text())["class_names"]
    if len(names) != 49 or len(set(names)) != 49:
        raise ValueError("Invalid frozen vocabulary")
    return names


def validation_groups(manifest):
    if sha256_file(manifest) != FROZEN_MANIFEST_SHA256:
        raise ValueError("Frozen split manifest SHA-256 mismatch")
    groups = {}
    for row in read_rows(manifest, ["clean_split", "clean_image_path", "allocation_group_id"]):
        if row["clean_split"] != "val":
            continue
        path = row["clean_image_path"]
        if not path.startswith("valid/images/"):
            raise ValueError(f"Unexpected frozen validation path {path}")
        image = "val/" + path.removeprefix("valid/")
        if image in groups or not row["allocation_group_id"]:
            raise ValueError(f"Missing group or duplicate validation image {image}")
        groups[image] = row["allocation_group_id"]
    if len(groups) != VALIDATION_IMAGES:
        raise ValueError(f"Expected {VALIDATION_IMAGES} frozen validation images")
    return groups


def validate_metadata(directory, names):
    path = directory / "validation_prediction_metadata.json"
    meta = json.loads(path.read_text())
    expected = {"checkpoint_sha256": OFFICIAL_CHECKPOINT, "freeze_sha256": BASELINE_FREEZE_SHA256, "split": "val",
                "images": VALIDATION_IMAGES, "class_names": names}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Invalid validation export provenance field {key}")
    if meta.get("export_complete") is not True:
        raise ValueError("Validation export is incomplete")
    args = meta["arguments"]
    if any(args.get(key) != value for key, value in BASELINE_SETTINGS.items()):
        raise ValueError("Validation export arguments differ from official baseline settings")
    for key in ["match_iou", "high_conf", "low_conf", "conf", "nms_iou"]:
        probability(args[key])
    if not 0 < args["match_iou"] <= 1 or not args["low_conf"] < args["high_conf"] or args["max_det"] < 1:
        raise ValueError("Invalid validation export thresholds")
    return meta


def probability(value):
    result = float(value)
    if not 0 <= result <= 1:
        raise ValueError(f"Invalid score or IoU {value!r}")
    return result


def verify_export(directory, groups, names, meta, *, prefix="validation"):
    """Audit a saved prediction export against frozen image membership and class order."""
    if prefix not in {"validation", "test"}:
        raise ValueError("Unsupported export prefix")
    image_ids = sorted(groups)
    index = {image: i for i, image in enumerate(image_ids)}
    shape = len(index), len(names)
    scores = np.zeros(shape)
    truth_counts = np.zeros(shape, dtype=int)
    detection_counts = np.zeros_like(truth_counts)
    counts = np.zeros((len(index), len(COUNT_FIELDS)), dtype=int)

    def rows(name, fields):
        path = directory / f"{prefix}_{name}.csv"
        for row in read_rows(path, ["image_id", *fields]):
            image = row["image_id"]
            if image not in index:
                raise ValueError(f"Foreign image in {path.name}: {image}")
            yield index[image], row

    preds, truths = {}, {}
    for kind, class_prefix, object_id, column, objects, class_counts in [
        ("predictions", "predicted", "prediction_id", 1, preds, detection_counts),
        ("ground_truth", "true", "gt_id", 0, truths, truth_counts),
    ]:
        fields = [object_id, f"{class_prefix}_class_id", f"{class_prefix}_class_name"]
        if kind == "predictions":
            fields.append("confidence")
        for i, row in rows(kind, fields):
            c = int(row[f"{class_prefix}_class_id"])
            if not 0 <= c < len(names) or row[f"{class_prefix}_class_name"] != names[c]:
                raise ValueError(f"Inconsistent {kind} class ID/name")
            key = (i, int(row[object_id]))
            if key[1] < 0 or key in objects:
                raise ValueError(f"Invalid or duplicate {kind} object {key}")
            if kind == "predictions":
                conf = probability(row["confidence"])
                if conf < meta["arguments"]["conf"]:
                    raise ValueError("Retained confidence below export confidence floor")
                scores[i, c] = max(scores[i, c], conf)
                objects[key] = (c, conf)
            else:
                objects[key] = c
            class_counts[i, c] += 1
            counts[i, column] += 1

    seen = set()
    for i, row in rows("symbol_scores", names):
        if set(row) != {"image_id", *names} or i in seen:
            raise ValueError("Unexpected score columns or duplicate score image")
        if not np.array_equal(scores[i], [probability(row[name]) for name in names]):
            raise ValueError(f"Exported score differs from retained maximum for {image_ids[i]}")
        seen.add(i)
    if len(seen) != len(index):
        raise ValueError("Missing image score rows")

    args = meta["arguments"]
    per_class = [Counter() for _ in names]
    object_errors = []
    for i, row in rows("detection_matches", MATCH_FIELDS[1:]):
        status = row["status"]
        if status not in {"tp", "fp", "fn"} or not row["reason"]:
            raise ValueError(f"Invalid match status or reason for {image_ids[i]}")
        confidence = None
        if status in {"tp", "fp"}:
            c = int(row["predicted_class_id"])
            confidence = probability(row["confidence"])
            key = i, int(row["prediction_id"])
            if preds.pop(key, None) != (c, confidence):
                raise ValueError(f"Missing, duplicated or inconsistent prediction match {key}")
            iou = probability(row["iou"])
            if status == "tp" and (int(row["true_class_id"]) != c or iou < args["match_iou"]):
                raise ValueError("TP fails class or IoU criterion")
        elif any(row[k] for k in ["prediction_id", "predicted_class_id", "confidence", "iou"]):
            raise ValueError("FN carries prediction fields")
        if status in {"tp", "fn"}:
            c = int(row["true_class_id"])
            key = i, int(row["gt_id"])
            if truths.pop(key, None) != c:
                raise ValueError(f"Missing, duplicated or inconsistent ground truth match {key}")
        elif row["true_class_id"] or row["gt_id"]:
            raise ValueError("FP claims a matched ground truth")
        counts[i, COUNT_FIELDS.index(status)] += 1
        per_class[c][status] += 1
        high_fp = status == "fp" and confidence >= args["high_conf"]
        low_tp = status == "tp" and confidence <= args["low_conf"]
        per_class[c]["high_confidence_fp"] += int(high_fp)
        per_class[c]["low_confidence_tp"] += int(low_tp)
        if status != "tp" or low_tp:
            object_errors.append(dict(**row, class_name=names[c], allocation_group_id=groups[image_ids[i]],
                                      high_confidence_fp=int(high_fp), low_confidence_tp=int(low_tp)))
    if preds or truths:
        raise ValueError("Object matches fail to cover every prediction and ground truth")
    seen.clear()
    for i, row in rows("image_manifest", COUNT_FIELDS):
        if i in seen or list(counts[i]) != [int(row[key]) for key in COUNT_FIELDS]:
            raise ValueError(f"Duplicate image or inconsistent counts for {image_ids[i]}")
        seen.add(i)
    if len(seen) != len(index):
        raise ValueError("Incomplete image manifest")
    capped_ids = {image_ids[i] for i in np.flatnonzero(counts[:, 1] == args["max_det"])}
    if np.any(counts[:, 1] > args["max_det"]) or set(meta["max_det_reached_images"]) != capped_ids:
        raise ValueError("Image detection counts disagree with the reported detection cap")
    totals = counts.sum(axis=0)
    if meta.get("summary_counts") != dict(zip(COUNT_FIELDS[2:], totals[2:])):
        raise ValueError("Metadata match totals differ from export tables")
    return image_ids, truth_counts, detection_counts, scores, per_class, object_errors


def reliability(y, scores):
    # Left-closed bins [0,.1), ..., [.9,1]. Zeros participate in the first bin.
    membership = np.minimum((scores * 10).astype(int), 9)
    bins = []
    ece = 0.0
    for k in range(10):
        members = membership == k
        n = int(members.sum())
        mean_score = float(scores[members].mean()) if n else None
        observed = float(y[members].mean()) if n else None
        if n:
            ece += n * abs(mean_score - observed) / len(y)
        bins.append(dict(bin_left=k / 10, bin_right=(k + 1) / 10, count=n,
                         positive_count=int(y[members].sum()), mean_score=mean_score, observed_presence=observed))
    return bins, ece, float(np.mean((scores - y) ** 2))


def precision_recall(y, scores):
    # Evaluate all images at once at each distinct threshold, including zero.
    values, groups = np.unique(scores, return_inverse=True)
    tp = np.bincount(groups, weights=y)[::-1].cumsum()
    calls = np.bincount(groups)[::-1].cumsum()
    precision = tp / calls
    positives = int(y.sum())
    recall = tp / positives if positives else None
    rows = [dict(threshold=float(threshold), predicted_positive=int(calls[k]), true_positive=int(tp[k]),
                 precision=float(precision[k]), recall=float(recall[k]) if positives else None)
            for k, threshold in enumerate(values[::-1])]
    ap = float(np.dot(np.diff(recall, prepend=0.), precision)) if positives else None
    return rows, ap


def summarize(groups, names, image_ids, truth, detections, scores, errors, high_conf):
    group_ids = np.asarray([groups[image] for image in image_ids])
    class_metrics, bins, curves = [], [], []
    for c, name in enumerate(names):
        y = truth[:, c] > 0
        scores_c = scores[:, c]
        retained = detections[:, c] > 0
        class_bins, ece, brier = reliability(y, scores_c)
        points, ap = precision_recall(y, scores_c)
        key = dict(class_id=c, class_name=name)
        bins.extend(dict(**key, **row) for row in class_bins)
        curves.extend(dict(**key, **row) for row in points)
        metrics = dict(**key, images=len(y), positives=int(y.sum()), negatives=int((~y).sum()),
                       prevalence=float(y.mean()), mean_score=float(scores_c.mean()),
                       high_score_absent_images=int(((scores_c >= high_conf) & ~y).sum()),
                       positive_groups=len(set(group_ids[y])),
                       negative_groups=len(set(group_ids[~y])), ground_truth_instances=int(truth[:, c].sum()),
                       retained_predictions=int(detections[:, c].sum()), no_detection_images=int((~retained).sum()),
                       positives_without_detection=int((y & ~retained).sum()),
                       mean_score_present=float(scores_c[y].mean()) if y.any() else None,
                       mean_score_absent=float(scores_c[~y].mean()) if (~y).any() else None,
                       presence_ap=ap, ece=ece, brier=brier)
        metrics.update({k: errors[c][k] for k in ["tp", "fp", "fn", "high_confidence_fp", "low_confidence_tp"]})
        class_metrics.append(metrics)
    y = (truth > 0).ravel()
    all_scores = scores.ravel()
    pooled_bins, ece, brier = reliability(y, all_scores)
    bins.extend(dict(class_id="", class_name="ALL (micro)", **row) for row in pooled_bins)
    return class_metrics, bins, curves, dict(ece=ece, brier=brier, prevalence=float(y.mean()))


def long_table(image_ids, groups, names, truth, detections, scores):
    for i, image in enumerate(image_ids):
        for c, name in enumerate(names):
            yield dict(image_id=image, allocation_group_id=groups[image], class_id=c, class_name=name,
                       y=int(truth[i, c] > 0), score=float(scores[i, c]), ground_truth_count=int(truth[i, c]),
                       retained_detection_count=int(detections[i, c]), has_detection=int(detections[i, c] > 0))


def run(export_dir, manifest, output_dir):
    from validation_diagnostic_report import write_report

    export_dir, manifest, output_dir = Path(export_dir), Path(manifest), Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Choose an empty diagnostics output directory: {output_dir}")
    groups = validation_groups(manifest)
    names = official_classes()
    meta = validate_metadata(export_dir, names)
    image_ids, truth, detections, scores, errors, detail = verify_export(export_dir, groups, names, meta)
    metrics, bins, curves, pooled = summarize(
        groups, names, image_ids, truth, detections, scores, errors, meta["arguments"]["high_conf"])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        out = Path(temp) / "report"
        write_csv(out / "validation_image_class.csv", long_table(image_ids, groups, names, truth, detections, scores),
                  PAIR_FIELDS)
        for file, table in [("class_metrics.csv", metrics), ("reliability_bins.csv", bins), ("presence_pr.csv", curves)]:
            write_csv(out / file, table, list(table[0]))
        write_csv(out / "object_errors.csv", detail, [*MATCH_FIELDS, "class_name", "allocation_group_id",
                                                      "high_confidence_fp", "low_confidence_tp"])
        selected = write_report(out, metrics, bins, curves, pooled, groups, detail, meta)
        write_json(out / "diagnostics_metadata.json",
                   dict(split="val", checkpoint_sha256=OFFICIAL_CHECKPOINT, manifest_sha256=FROZEN_MANIFEST_SHA256,
                        export_metadata_sha256=sha256_file(export_dir / "validation_prediction_metadata.json"),
                        images=len(image_ids), allocation_groups=len(set(groups.values())), classes=len(names),
                        image_class_rows=int(scores.size), micro=pooled, selected_classes=selected,
                        export_arguments=meta["arguments"], object_counts=meta["summary_counts"]))
        out.replace(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen clean_split_manifest.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty directory")
    args = parser.parse_args()
    run(args.export_dir, args.manifest, args.output_dir)
    print(f"Validation diagnostics saved to {args.output_dir}")


if __name__ == "__main__":
    main()
