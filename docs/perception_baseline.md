# Care-symbol detection baseline

This implementation follows the November 23, 2026 detector-only specification. Material and color are known/manual metadata for later experiments. No material/color classifier, OCR, planner, calibration, or UI is added. Earlier project documents and the existing compatibility prototype are preserved as historical context; they do not define this implementation's scope.

The baseline fine-tunes **pretrained YOLOv8n** through Ultralytics. It is intended to generate real detections, errors, and confidence scores for later experiments, not maximize leaderboard performance. No detector has been trained or evaluated on the real dataset in this first pass. Synthetic smoke-test results are kept outside research results.

## Setup and data

Use Python 3.10+ (verified here with Python 3.11). Install a platform-appropriate PyTorch build for your GPU, then:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Ultralytics is pinned to `8.4.216`; each model run records dependency versions, seed, arguments, and checkpoint SHA-256 where applicable. For exact replication, also save `python -m pip freeze` with the run. Deterministic options reduce variability but do not guarantee identical results across GPU models, drivers, or library versions.

Follow [data preparation](../data/README.md) first. The downloaded annotations include polygons. The original audit intentionally fails strict box-format validation; the separate prepared dataset converts polygon min/max coordinates to detection boxes and keeps all original splits. Audit counts refer to annotation instances, not independent garments.

## Recommended first run

Use **30 epochs, batch 16, image size 640, CUDA device 0, seed 42**, on a Colab/Kaggle CUDA GPU or a local CUDA host. Early stopping patience is 10 epochs. If memory is insufficient, use batch 8 and record the change. Avoid choosing settings by test-set performance.

YOLOv8n loads pretrained weights, uses AdamW with initial learning rate 0.001, and retains only mild translation/scale augmentation. Flips, mosaic, mixup, rotation, and color jitter are disabled for this first interpretable grayscale-symbol baseline. The input data already contains visibly transformed examples. Existing rare classes remain in the task; do not oversample or collapse them in this first run.

The inspected Apple M1 has MPS but no CUDA. A local alternative is `--device mps --batch 8 --workers 0`; CUDA is the recommended first full run. CPU is suitable for tests and debugging but will be slower for training.

All commands below run from the repository root. The prepared dataset already exists in this local checkout. Elsewhere, create it using the data README first.

Audit and configuration dry run (does **not** load weights or train):

```bash
python code/perception/train_detector.py \
  --data data/laundry_symbols_detection/data.yaml \
  --epochs 30 --batch 16 --imgsz 640 --device 0 --seed 42 \
  --output-dir runs/laundry_yolov8n_dry_run --dry-run
```

First actual training command, to run only after reviewing the audit:

```bash
python code/perception/train_detector.py \
  --data data/laundry_symbols_detection/data.yaml \
  --epochs 30 --batch 16 --imgsz 640 --device 0 --seed 42 \
  --output-dir runs/laundry_yolov8n_baseline
```

The training script reruns the full audit before loading `yolov8n.pt`. Structural errors block training. Imbalance and cross-split overlap are reported as scientific limitations, with splits retained as requested. Pretrained weights may download on the actual training run. Training uses validation only; test data does not select `best.pt`. Existing model runs are not overwritten.

Exact held-out test evaluation command:

```bash
python code/perception/evaluate_detector.py \
  --data data/laundry_symbols_detection/data.yaml \
  --weights runs/laundry_yolov8n_baseline/weights/best.pt \
  --batch 16 --imgsz 640 --device 0 --seed 42 \
  --conf 0.001 --nms-iou 0.7 --max-det 1000 --output-dir results
```

Exact research prediction/error export command:

```bash
python code/perception/predict_detector.py \
  --data data/laundry_symbols_detection/data.yaml \
  --weights runs/laundry_yolov8n_baseline/weights/best.pt \
  --batch 16 --imgsz 640 --device 0 --seed 42 \
  --conf 0.001 --nms-iou 0.7 --max-det 1000 --match-iou 0.5 \
  --output-dir results
```

Choose a fresh output directory for later evaluations/exports; existing result files are protected. If a run fails, files without a completed `prediction_metadata.json` are partial and must not be consumed. NMS time-limit warnings abort export/evaluation rather than silently recording unprocessed images as empty detections. Reduce batch size and rerun in a fresh directory if that happens.

## Output contracts

| Output | Meaning |
|---|---|
| `results/dataset_audit_original/` | Strict audit of the original mixed-format export; errors retained |
| `results/dataset_audit/` | Full prepared-data audit, all 49 class counts, manifest, and split-overlap details |
| `results/data_preparation/` | Explicit polygon-conversion log and preparation metadata |
| `runs/laundry_yolov8n_baseline/weights/best.pt` | Checkpoint selected using validation data |
| `runs/laundry_yolov8n_baseline/` | Training metrics, requested configuration, resolved YAML, audit, provenance, plots, and `last.pt` |
| `results/classification_metrics.json` | Detection mAP@50, mAP@50:95, macro precision/recall, and provenance; filename retained from requested contract |
| `results/per_class_metrics.csv` | All classes, GT instance/image counts, precision, recall, AP@50, AP@50:95 |
| `results/test_predictions.csv` | One row per retained predicted box, class, confidence, normalized xywh, and prediction ID |
| `results/test_ground_truth.csv` | One row per test GT box, class, normalized xywh, and GT ID |
| `results/test_symbol_scores.csv` | One row per test image, `image_id` plus all 49 class score columns |
| `results/test_detection_matches.csv` | TP/FP/FN records, IDs, matching IoU, reason, and TP/FP confidences |
| `results/test_image_manifest.csv` | Every test image, object/detection counts and TP/FP/FN totals |
| `results/prediction_metadata.json` | Complete-export marker, thresholds, class order, seed, versions, checkpoint hash, truncation warnings |
| `results/error_analysis.json` | Matching definition, error totals, and qualitative example index |
| `results/figures/detection_examples/` | At most 3 images per requested diagnostic category, after real inference |

`image_id` includes split plus the image's relative path, retaining extensions and subdirectories. Coordinates are normalized to the original image dimensions. A prediction ID or GT ID is local to its image and zero-based.

Each symbol-score column holds the **maximum retained detection confidence** for that class in that image. No retained detection means zero, including images with no predictions at all. Scores are neither ground truth nor calibrated class-presence probabilities. Repeated detections are intentionally reduced only in this summary; full boxes are retained in the detection export.

Standard `Results.boxes` returns **post-NMS confidences**, not raw logits or complete per-candidate class vectors. Logits are not reconstructed from confidence values. The export records this limitation. Candidates below `--conf`, suppressed by class-aware NMS, or beyond `--max-det` are not retained; any image hitting `max-det` is flagged. The prediction API selects the best class per candidate before NMS; Ultralytics validation may use multi-label candidates. These are related but distinct output conventions.

## Matching and qualitative analysis

Sort detections within each image by descending confidence, with original prediction index as a deterministic tie-break. A prediction is a TP only if it has the same class as an unused GT box and IoU ≥ 0.5. Choose the eligible GT with highest IoU, breaking ties by GT index. Each GT is used at most once. All remaining predictions are FP; all remaining GT are FN. Wrong-class overlap remains FP plus FN, not a correct detection.

FP reasons distinguish duplicate detection, class confusion at sufficient overlap, and localization/background. “Wrong high/low confidence” means an unmatched FP under this rule; it does not necessarily mean wrong class. Qualitative bins use confidence ≥0.8 for high and ≤0.3 for low. First qualifying images in sorted order are shown, at most one example per image/category. Missing categories are reported empty rather than fabricated. Each figure shows GT on the left and a focal TP/FP/FN on the right.

This diagnostic matching is independent of Ultralytics' built-in AP matching. Precision and recall in the metrics files use the library's selected F1 operating point, not a fixed confidence of 0.5. Classes absent from the test annotations have undefined AP (`null`/blank), not an imputed global mAP. Classes present but with no successful predictions receive zero performance. Both observed image counts and per-class GT counts are checked before publishing metrics.

## Research limitations to review

Keep the supplied split for this baseline, but review exact-image and filename-family overlap before making independent-source generalization claims. A filename before `.rf.` is a heuristic source identifier and can collide, especially generic names; inspect examples before treating it as a garment ID. Identical decoded pixels are stronger duplication evidence. A later group-separated robustness experiment should be documented separately rather than silently replacing this baseline split.

Very rare classes have unstable per-class AP. A one-instance test class cannot provide a credible estimate of broad reliability. Chart images may contain many mutually incompatible care symbols and are not one-garment care profiles. Later planning experiments need curated garment-level records and a documented mapping; this task does not implement that mapping. Material and color remain manually known.

Preserve held-out test data for final evaluation. Any later confidence calibration or decision-threshold selection must use a separate validation/calibration partition. This implementation makes no calibration claim.

API references: [Ultralytics training](https://docs.ultralytics.com/modes/train/), [validation](https://docs.ultralytics.com/modes/val/), and [prediction](https://docs.ultralytics.com/modes/predict/). Implementation compatibility was also checked against the installed, pinned source.

**Manual label review required:** visual checks found clear class/text inconsistencies in a supplied chart. See [the concrete review records](../results/semantic_annotation_review.csv). Structural validation does not establish semantic truth; no semantic relabeling was performed.

## Updated data allocation

For the next experiment, the [pre-training integrity report](../results/pretraining_integrity_report.md) supersedes the original-split commands above: use `data/laundry_symbols_clean/data.yaml`, a new training run directory, and `results/clean_baseline` for future evaluation/prediction exports. Review annotation findings first. Existing original-split artifacts are preserved.
