# Four-label care-symbol recognition and laundry planning (experimental)

This folder documents the December 2026 Colab experiments. It **does not replace** the older structured-garment / pairwise-MLP prototype in `code/`.

## Scope and data
- Recognized image-level labels: `30C`, `40C`, `hand_wash`, `DN_wash`.
- YOLO bounding-box annotations were converted into multi-hot image-level labels.
- New dataset: 5,626 train images (20 images with missing annotations excluded), 1,608 validation, 809 test.
- Training positives: 2,334 / 2,124 / 735 / 599 (respectively). Counts may include augmentation and are **not** independent original photographs.
- CSV schema: `image_path,30C,40C,hand_wash,DN_wash,out_of_scope`.
- The raw dataset, any photo exports, and model checkpoints are **not stored in Git**.

## Implemented in Colab
1. Pretrained ResNet18; 4 sigmoid outputs; class-weighted BCE, partial backbone freezing, mild augmentation and early stopping.
2. Single-temperature scaling fitted on the validation split, with per-class thresholds selected on validation.
3. A four-label machine-wash *eligibility proxy*: 30°C/40°C candidates, hand-wash/do-not-wash blocked or referred for review; uncertain cases are referred for manual review.
4. Capacity-limited grouping (four simulated garments per batch) and a comparison of oracle, deterministic, raw-score and calibrated-score decisions.

## Findings and caveats
- Best validation micro-F1: **0.4948**. Test binary ECE: **0.2092 raw**, **0.1778 calibrated**.
- Planner, risk limit 0.20 on 809 test photographs: deterministic 602 candidates / 188 false accepts; raw-score 342 / 92; calibrated-score 120 / 37.
- The *calibrated candidate error rate* was **37/120 = 30.8%**, versus **92/342 = 26.9%** for raw-score screening. Better ECE **did not** imply better downstream selective error rate.
- At risk limit 0.10 the calibrated planner accepted 21, with 8 false accepts; results are exploratory.
- All recorded conflict graphs had **zero edges** under the four-label, 30°C-compatible program assumption. Thus results mainly demonstrate **uncertainty-aware eligibility screening and capacity-constrained grouping**, not optimization of a rich incompatibility graph.
- Every photograph is treated as one simulated garment; actual fabric/color/cycle requirements and physical garment safety were not evaluated.
- Some images may be augmented or visually duplicated across splits. Filename-only overlap checks do not rule this out. Test results have been inspected during experimentation; do not describe them as a pristine final holdout.

## Integration
`planner_core.py` provides dependency-free, small-scale grouping rules and smoke-testable functions. To reproduce the **full trained perception pipeline**, use the matching Colab scripts/checkpoint produced in the experiment; the data and trained model are intentionally omitted here. Run `python -m unittest discover -s experiments/washing_4label -p 'test_*.py'` for rules tests.

See [experiment results](../../docs/washing_four_label_experiment_results.md).
