# First-pass care-symbol detection summary — 2026-11-23

> **Historical pre-training snapshot.** The statuses and split sizes below describe the initial November 23 audit only. They do not describe the completed YOLO experiment. The final detector training and planning results are documented in [final results](../docs/final_results.md), and the official run configuration is recorded in [the baseline registry](official_baseline/baseline_20261203_173607.json). This dated report remains available to document the data-quality investigation.

Implemented locally in the team repository `mcong-h/Deep-Learning-and-AI-Project`, branch `codex/care-symbol-baseline`, based on commit `65ecb53`. No remote push, detector training, calibration, planner, or frontend was performed. Existing project documentation and prototype code were preserved.

**Decision: review label quality before launching a credible research baseline.** The implementation and prepared dataset are structurally ready. Semantic label mismatches and extensive apparent source overlap mean the labels/splits should not yet be treated as reliable independent-garment evaluation data.

## Measured data

| Split | Images | Label files | Objects | Polygons converted |
|---|---:|---:|---:|---:|
| Train | 5,645 | 5,645 | 34,770 | 933 |
| Validation | 1,587 | 1,587 | 10,360 | 277 |
| Test | 811 | 811 | 5,175 | 139 |
| **Total** | **8,043** | **8,043** | **50,305** | **1,349** |

All images decode and are 640×640. Files are stored in RGB mode despite grayscale preprocessing in the export metadata. No image/label pairs are missing, no orphan labels were found, and no empty labels were found. All 49 classes have annotations in every split. Object counts are annotation counts, not independently verified semantic truth.

## Format and annotation findings

- The raw YAML uses incorrect leading `../` split paths for this download layout. Scripts resolve these with audit warnings; the original YAML is preserved.
- **1,349 rows across 350 images are polygons**, not five-field detection boxes. The separate prepared dataset converts normalized polygon vertices to enclosing axis-aligned boxes. Original files and split membership are retained. Conversion logs are in `results/data_preparation/`.
- Prepared labels have no malformed rows, invalid class IDs, non-finite coordinates, out-of-range boxes, or duplicate annotation rows. Two training boxes have a dimension below 2 pixels; these are retained and flagged in `annotation_issues.csv`.
- **Visual semantic concerns:** one supplied chart labels a printed 95°C symbol as `40C`, plain iron as `line_dry`, a one-dot iron as `iron_medium`, tumble-dry/no-heat as `dry_clean_petrol_only`, and wring as `tumble_dry_normal`. Five concrete records are saved in `semantic_annotation_review.csv` and illustrated in `figures/semantic_annotation_review.png`. These are review findings, not automatic relabels. Similar transformed chart images may repeat these errors.
- The metadata says no augmentation in this export, while reviewed images visibly include rotations/reflections/noise. That does not establish their upstream processing history.

## Split usability

The existing split is technically runnable and has been kept exactly as requested. It is **not established as independent-source evaluation**:

- 2 cross-split exact-byte/decoded-pixel duplicate groups: one train/validation pair and one validation/test pair.
- 379 of 383 filename-prefix families span splits (prefix before `.rf.`). These groups contain 5,613 train images, 1,580 validation images, and all 811 test images.
- Filename families are a heuristic and generic names may collide; they are not verified garment IDs. Reviewed transformed chart families provide concrete evidence that some variants share a source.
- Keep the supplied split for a labeled provisional baseline. Review label errors and source groups before drawing scientific conclusions; consider a separately documented source-group holdout later. Do not silently resplit or move test data into training.
- Multi-symbol charts are not single garment profiles. Later planning needs curated garment-level ground truth, while material/color remain manually known.

## Class distribution

Largest/smallest training class ratio: **1,152.2:1** (`DN_bleach` 5,761 vs `drip_dry_in_shade` 5). Ten classes have fewer than 50 training objects; thirteen have fewer than 1% of the largest class. The rarest class has only one test object. Such per-class AP estimates will be unstable.

Most common training classes: `DN_bleach` (5,761), `DN_tumble_dry` (4,077), `DN_dry_clean` (3,446), `iron_low` (2,775), `30C` (2,750).

Rarest training classes: `drip_dry_in_shade` (5), `tumble_dry_high` (26), `steam` (27), `natural_dry` (29), `DN_wet_clean` (30), `wring` (32), `tumble_dry_no_heat` (36), `dry_clean_no_steam` (41), `dry_clean_reduced_moisture` (41), `dry_clean_short_cycle` (47).

Classes below 1% of the largest training count: `DN_dry`, `DN_wet_clean`, `chlorine_bleach`, `drip_dry_in_shade`, `dry_clean_low_heat`, `dry_clean_no_steam`, `dry_clean_reduced_moisture`, `dry_clean_short_cycle`, `natural_dry`, `steam`, `tumble_dry_high`, `tumble_dry_no_heat`, `wring`.

| ID | Class | Train | Validation | Test | Total |
|---:|---|---:|---:|---:|---:|
| 0 | 30C | 2,750 | 774 | 426 | 3,950 |
| 1 | 40C | 2,304 | 682 | 333 | 3,319 |
| 2 | 50C | 204 | 88 | 41 | 333 |
| 3 | 60C | 242 | 66 | 32 | 340 |
| 4 | 70C | 126 | 59 | 22 | 207 |
| 5 | 95C | 233 | 72 | 30 | 335 |
| 6 | DN_bleach | 5,761 | 1,631 | 821 | 8,213 |
| 7 | DN_dry | 57 | 28 | 10 | 95 |
| 8 | DN_dry_clean | 3,446 | 910 | 483 | 4,839 |
| 9 | DN_iron | 1,727 | 482 | 212 | 2,421 |
| 10 | DN_steam | 69 | 32 | 11 | 112 |
| 11 | DN_tumble_dry | 4,077 | 1,152 | 585 | 5,814 |
| 12 | DN_wash | 854 | 250 | 117 | 1,221 |
| 13 | DN_wet_clean | 30 | 15 | 4 | 49 |
| 14 | DN_wring | 198 | 64 | 32 | 294 |
| 15 | bleach | 122 | 44 | 21 | 187 |
| 16 | chlorine_bleach | 56 | 16 | 17 | 89 |
| 17 | drip_dry | 244 | 83 | 33 | 360 |
| 18 | drip_dry_in_shade | 5 | 2 | 1 | 8 |
| 19 | dry_clean | 94 | 41 | 21 | 156 |
| 20 | dry_clean_any_solvent | 112 | 42 | 20 | 174 |
| 21 | dry_clean_any_solvent_except_trichloroethylene | 2,190 | 715 | 357 | 3,262 |
| 22 | dry_clean_low_heat | 52 | 27 | 10 | 89 |
| 23 | dry_clean_no_steam | 41 | 24 | 7 | 72 |
| 24 | dry_clean_petrol_only | 171 | 67 | 32 | 270 |
| 25 | dry_clean_reduced_moisture | 41 | 24 | 7 | 72 |
| 26 | dry_clean_short_cycle | 47 | 26 | 9 | 82 |
| 27 | dry_flat | 583 | 173 | 106 | 862 |
| 28 | hand_wash | 782 | 240 | 117 | 1,139 |
| 29 | iron | 59 | 28 | 17 | 104 |
| 30 | iron_high | 275 | 90 | 44 | 409 |
| 31 | iron_low | 2,775 | 796 | 444 | 4,015 |
| 32 | iron_medium | 1,720 | 500 | 247 | 2,467 |
| 33 | line_dry | 301 | 101 | 41 | 443 |
| 34 | line_dry_in_shade | 60 | 19 | 17 | 96 |
| 35 | machine_wash_delicate | 121 | 44 | 12 | 177 |
| 36 | machine_wash_normal | 155 | 53 | 28 | 236 |
| 37 | machine_wash_permanent_press | 89 | 37 | 11 | 137 |
| 38 | natural_dry | 29 | 11 | 8 | 48 |
| 39 | non_chlorine_bleach | 427 | 153 | 60 | 640 |
| 40 | shade_dry | 156 | 58 | 24 | 238 |
| 41 | steam | 27 | 9 | 3 | 39 |
| 42 | tumble_dry_high | 26 | 16 | 6 | 48 |
| 43 | tumble_dry_low | 936 | 280 | 132 | 1,348 |
| 44 | tumble_dry_medium | 388 | 119 | 64 | 571 |
| 45 | tumble_dry_no_heat | 36 | 25 | 11 | 72 |
| 46 | tumble_dry_normal | 384 | 129 | 52 | 565 |
| 47 | wet_clean | 156 | 53 | 33 | 242 |
| 48 | wring | 32 | 10 | 4 | 46 |

![Measured training class distribution](figures/class_distribution.png)

## Implementation and verification

Created the four requested CLI scripts (`inspect_dataset.py`, `train_detector.py`, `evaluate_detector.py`, `predict_detector.py`) plus shared dataset/runtime/matching helpers and explicit `prepare_detection_dataset.py`. Added minimal requirements, data documentation, baseline run guide, audit reports, class-frequency and annotation figures, ground-truth export, and unit tests. Appended ignore rules and short links to the existing root and perception READMEs. Existing research documents and compatibility code are unchanged.

Validation completed: 11 unit tests, Python compilation, CLI help, full prepared-data audit, training dry run, and actual Ultralytics evaluation/prediction smoke tests using a random 49-class checkpoint on two tiny synthetic images. No optimizer steps or real model performance measurements were performed. The synthetic outputs are outside research results.

Independent code review identified two output-integrity risks, both fixed: NMS timeouts now abort rather than export artificial zero detections, and evaluation checks the processed image count as well as GT counts.

## Recommended first training configuration

After reviewing label quality: **YOLOv8n pretrained, 30 epochs, batch 16, 640 pixels, CUDA device 0, seed 42**, patience 10, AdamW learning rate 0.001. If CUDA memory is insufficient, use batch 8. Local Apple M1 alternative: `--device mps --batch 8 --workers 0`; no CUDA was detected locally. No class weighting or resampling is introduced in the baseline.

Run from the repository root. The prepared data directory already exists locally. For a new host, follow `data/README.md`.

```bash
python -m pip install -r requirements.txt
python code/perception/train_detector.py \
  --data data/laundry_symbols_detection/data.yaml \
  --epochs 30 --batch 16 --imgsz 640 --device 0 --seed 42 \
  --output-dir runs/laundry_yolov8n_baseline
```

Exact held-out test evaluation command:

```bash
python code/perception/evaluate_detector.py \
  --data data/laundry_symbols_detection/data.yaml \
  --weights runs/laundry_yolov8n_baseline/weights/best.pt \
  --batch 16 --imgsz 640 --device 0 --seed 42 \
  --conf 0.001 --nms-iou 0.7 --max-det 1000 --output-dir results
```

Exact confidence/error export command:

```bash
python code/perception/predict_detector.py \
  --data data/laundry_symbols_detection/data.yaml \
  --weights runs/laundry_yolov8n_baseline/weights/best.pt \
  --batch 16 --imgsz 640 --device 0 --seed 42 \
  --conf 0.001 --nms-iou 0.7 --max-det 1000 --match-iou 0.5 \
  --output-dir results
```

## Available and future outputs

Available now: audit JSON/CSVs, all 49 class counts, image/label hash manifest, cross-split overlap list, polygon-conversion record, visual annotation review, frequency chart, and actual `test_ground_truth.csv` (5,175 rows).

After training/evaluation/inference: `best.pt`, `classification_metrics.json` (detection metrics despite requested filename), `per_class_metrics.csv`, `test_predictions.csv`, `test_symbol_scores.csv`, `test_detection_matches.csv`, `test_image_manifest.csv`, `prediction_metadata.json`, `error_analysis.json`, and `figures/detection_examples/`. None of these trained-model results is fabricated in this first pass.

Symbol scores contain one row for every test image and the maximum retained confidence for each of 49 classes. Zero means no retained detection, not verified absence. Confidences are uncalibrated and post-NMS; raw logits are not exposed by the standard API. Thresholds, max detections, checkpoint hash, class order, and versions are recorded. A detection is correct only under descending-confidence, one-to-one, same-class matching at IoU ≥0.5.

Full contracts, scope limits, provenance, and API references: [perception baseline guide](../docs/perception_baseline.md).
