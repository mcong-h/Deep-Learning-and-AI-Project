# Pre-training dataset integrity report

No YOLO training was run. The original download and prior prepared dataset remain intact. The new gitignored dataset is `data/laundry_symbols_clean/`. All 8,043 images, all 50,305 objects, and all 49 classes are retained. No semantic labels were corrected, classes dropped, or classes merged. “Clean” describes the split grouping, not a guarantee of correct annotations.

## Final split

| Split | Original images | Clean images | Original objects | Clean objects | Allocation groups |
|---|---:|---:|---:|---:|---:|
| train | 5645 | 5626 | 34770 | 34806 | 241 |
| val | 1587 | 1608 | 10360 | 10314 | 82 |
| test | 811 | 809 | 5175 | 5185 | 39 |

All classes have training examples. `drip_dry_in_shade` occurs in only one allocation group (8 objects); that entire group is reserved for training, leaving no validation/test support. Its held-out AP must be undefined. This limitation cannot be solved by splitting variants across folds.

## Leakage investigation and methodology

The original family heuristic used the complete filename prefix before `.rf.` (the Roboflow export hash), not substring similarity. There were 383 prefixes, of which 379 spanned multiple original splits. Those spanning families contained 5,613 train images, 1,580 validation images and all 811 original test images. This is evidence of possible source overlap, not proof that each prefix is one garment.

Two exact duplicate groups crossed original splits, involving four images:

| Image ID | Original split | Final clean split |
|---|---|---|
| train/images/istockphoto-519269804-612x612_jpg.rf.323bf871e3523d099b78e200af1b2a34.jpg | train | test |
| val/images/istockphoto-519269804-612x612_jpg.rf.e75172bf8883d572b8cd4c643d59000d.jpg | val | test |
| val/images/eqwr_jpg.rf.57934d84579ed0c05745e1ca7547d7f7.jpg | val | train |
| test/images/eqwr_jpg.rf.34d76380c14ac08a94dc08b21eb2515a.jpg | test | train |

SHA-256 of file bytes and hashes of decoded RGB pixels were checked separately. One duplicate pair crossed train/validation; the other crossed validation/test. All exact duplicates are retained but co-located. `duplicate_inventory.csv` includes within-split duplicate groups too.

**Visual check:** 24 seeded random families plus the eight largest families yielded 32 distinct families and 128 sampled variants (four per family). Most sampled families show recognizably related photographs with rotations, reflections, noise or contrast changes. Four sampled normalized families (`114`, `2`, `3`, `5`) contain mixed sources or unrelated labels. The heuristic is useful but not a reliable one-to-one garment identifier. These mixed families remain together conservatively; we do not split ambiguous families based on guesses. `family_visual_review.csv` records every family assessment.

**More conservative names:** case-folding and stripping repeated `_jpg`, `_jpeg`, `_png` suffixes joins three basename variants: `2_JPG_jpg`/`2_jpg`, `images_jpeg_jpg`/`images_png_jpg`, and the two `istockphoto-184396984-612x612` suffix variants. This gives 380 normalized families. Generic-name collisions can over-group unrelated images, which reduces effective sample size but avoids splitting potentially related images.

**Cross-name search:** for every image, compute a 63-bit perceptual hash from the median-thresholded low-frequency 8×8 DCT block excluding DC after 32×32 grayscale resizing. Compare across eight 90-degree-rotation/reflection variants; retain family-pair candidates at Hamming distance ≤6. The 2,096 candidate family edges included many false matches from noisy/washed-out images and similar borders. Therefore perceptual distance alone was not used to merge them.

For each candidate family pair, retain its lowest-distance representative pair and verify ORB features (1,500-feature cap), two-neighbor ratio <0.75, homography RANSAC at 5-pixel tolerance, at least 20 inliers, inlier ratio ≥0.5, and spatial span ≥15% in both dimensions of both images. Thirteen links passed and were visually reviewed; all show related imagery. Five additional conservative links were recorded from the visual grids (including OVO, SUPERDRY, and repeated care-label photos). `source_group_links.csv` records the 18 accepted edges and their evidence. Original filenames in each pair remain traceable.

**Grouping:** union normalized families, exact-byte/decoded-image duplicates, and the 18 accepted cross-name links into 362 allocation groups. No identified family, duplicate component, or accepted related-source component crosses a clean split. This does not prove absence of unknown cross-name overlap: the hash shortlist can miss crop/viewpoint changes, and reviewing the lowest-distance representative can miss other informative pairs. Group IDs are conservative source proxies, not verified garment identities.

**Allocation:** fixed NumPy RNG seed 42; target proportions 70/20/10; 20 random starts with 12,000 proposed whole-group moves per start. Minimize normalized squared class-count and image-count deviations (image term weight 5), with a missing-fold class penalty for classes represented by at least three groups, and a strong penalty for any class absent from training. Keep only improving moves and choose the lowest-cost restart. There is no model fitting or selection using detector performance. Inputs and final manifest are frozen; verification JSON records their hashes.

## Washing-related class support

Counts refer to supplied annotations, not verified semantic truth. Images and independent allocation groups are different units. Our descriptive support rule for a main-experiment candidate is at least 100 clean-test instances, 10 test groups, 5 validation groups, and 10 training groups. This is a conservative screening heuristic, not a power analysis or a guarantee of precise estimates.

| Class | Total | Train | Validation | Test | Distinct images (all) | Test groups | Recommendation |
|---|---:|---:|---:|---:|---:|---:|---|
| 30C | 3950 | 2754 | 794 | 402 | 3413 | 18 | Main candidate, after label review |
| 40C | 3319 | 2316 | 678 | 325 | 2999 | 16 | Main candidate, after label review |
| 50C | 333 | 190 | 81 | 62 | 208 | 4 | Exploratory |
| 60C | 340 | 250 | 65 | 25 | 252 | 2 | Exploratory |
| 70C | 207 | 132 | 63 | 12 | 142 | 1 | Exploratory |
| 95C | 335 | 218 | 63 | 54 | 228 | 2 | Exploratory |
| DN_bleach | 8213 | 5835 | 1633 | 745 | 7093 | 33 | Main candidate, after label review |
| DN_wash | 1221 | 843 | 233 | 145 | 836 | 6 | Exploratory |
| bleach | 187 | 91 | 57 | 39 | 170 | 4 | Exploratory |
| hand_wash | 1139 | 799 | 228 | 112 | 1065 | 9 | Exploratory |
| machine_wash_delicate | 177 | 130 | 31 | 16 | 171 | 2 | Exploratory |
| machine_wash_normal | 236 | 170 | 43 | 23 | 216 | 3 | Exploratory |
| machine_wash_permanent_press | 137 | 90 | 31 | 16 | 131 | 2 | Exploratory |
| non_chlorine_bleach | 640 | 451 | 119 | 70 | 615 | 4 | Exploratory |

The main quantitative subset is **30C, 40C, and DN_bleach**, conditional on resolving relevant annotation concerns. Temperature errors are consequential; the known 95C→40C label must not be treated as reliable truth in a downstream safety benchmark.

**hand_wash and DN_wash remain essential safety concepts** but have only 9 and 6 held-out source groups, respectively. Keep them in the 49-class detector and exploratory safety analysis; do not infer that washing is allowed because these classes lack statistical support. Collect or curate more independently sourced, correctly labeled examples before making broad quantitative claims about their safety performance. The remaining candidate classes are exploratory under the stated rule, particularly 70C with one test group and the wash-cycle classes with two or three. A benchmark restricted to the three main candidates does not answer the full laundry-safety research question.

## Focused annotation review

For each of the 14 candidates, sample eight distinct allocation groups and one random annotated instance from each, seed 42: **112 crops reviewed**. Samples were drawn before the final extra source unions, then their IDs were joined to the final manifest; the review CSV records final groups/splits. This avoids selecting only easy images, but it is not an instance-weighted error-rate estimate. Figures include a red target box and contextual pixels.

26 sampled objects were flagged: most are too noisy, dark, blurred or washed out to verify; these are not automatically semantic errors. There are also clipped-box concerns, an ambiguous rotated temperature glyph, and a likely semantic error where `machine_wash_delicate` covers a square/circle drying symbol. That last case needs taxonomy review, not an invented replacement class. The complete row-level findings and figures are in `wash_annotation_review.csv` and `figures/integrity_review/`. Unflagged crops mean only “no obvious issue in this sample.”

The earlier clearly visible printed 95C symbol labeled 40C remains a confirmed review concern. `correction_recommendations.csv` preserves all five previously documented correction recommendations, with image/GT IDs, old and suggested classes, evidence, and `applied=False`. No ambiguous annotation was silently changed. Annotation quality therefore remains a prerequisite for trusted downstream ground truth, even though structural and split checks now pass.

Two one-pixel-wide boxes from the original audit are retained and flagged by the full clean-data audit. More broadly, multi-symbol chart images are not individual garment profiles; planning experiments need curated garment-level records rather than treating every chart as one garment.

## Polygon conversion

All 1,349 original polygon rows were rechecked against the prepared boxes. For normalized vertices, x_center=(xmin+xmax)/2, y_center=(ymin+ymax)/2, width=xmax−xmin, height=ymax−ymin. Serialization uses 12 significant digits; equality was verified to 1e-10. No converted box is degenerate or outside [0,1]. All 50,305 prepared boxes passed the same bounds/positive-area checks. Clean labels are byte-identical copies of the prior prepared labels. Original polygons remain unchanged; see `polygon_conversion_verification.json` and `data_preparation/polygon_conversions.csv`.

## All 49 classes

| ID | Class | Total | Clean train | Clean validation | Clean test |
|---:|---|---:|---:|---:|---:|
| 0 | 30C | 3950 | 2754 | 794 | 402 |
| 1 | 40C | 3319 | 2316 | 678 | 325 |
| 2 | 50C | 333 | 190 | 81 | 62 |
| 3 | 60C | 340 | 250 | 65 | 25 |
| 4 | 70C | 207 | 132 | 63 | 12 |
| 5 | 95C | 335 | 218 | 63 | 54 |
| 6 | DN_bleach | 8213 | 5835 | 1633 | 745 |
| 7 | DN_dry | 95 | 43 | 23 | 29 |
| 8 | DN_dry_clean | 4839 | 3405 | 958 | 476 |
| 9 | DN_iron | 2421 | 1695 | 473 | 253 |
| 10 | DN_steam | 112 | 43 | 40 | 29 |
| 11 | DN_tumble_dry | 5814 | 4019 | 1232 | 563 |
| 12 | DN_wash | 1221 | 843 | 233 | 145 |
| 13 | DN_wet_clean | 49 | 38 | 5 | 6 |
| 14 | DN_wring | 294 | 199 | 71 | 24 |
| 15 | bleach | 187 | 91 | 57 | 39 |
| 16 | chlorine_bleach | 89 | 53 | 17 | 19 |
| 17 | drip_dry | 360 | 247 | 74 | 39 |
| 18 | drip_dry_in_shade | 8 | 8 | 0 | 0 |
| 19 | dry_clean | 156 | 87 | 40 | 29 |
| 20 | dry_clean_any_solvent | 174 | 91 | 40 | 43 |
| 21 | dry_clean_any_solvent_except_trichloroethylene | 3262 | 2293 | 652 | 317 |
| 22 | dry_clean_low_heat | 89 | 60 | 23 | 6 |
| 23 | dry_clean_no_steam | 72 | 43 | 23 | 6 |
| 24 | dry_clean_petrol_only | 270 | 141 | 74 | 55 |
| 25 | dry_clean_reduced_moisture | 72 | 43 | 23 | 6 |
| 26 | dry_clean_short_cycle | 82 | 53 | 23 | 6 |
| 27 | dry_flat | 862 | 601 | 174 | 87 |
| 28 | hand_wash | 1139 | 799 | 228 | 112 |
| 29 | iron | 104 | 45 | 23 | 36 |
| 30 | iron_high | 409 | 265 | 101 | 43 |
| 31 | iron_low | 4015 | 2818 | 784 | 413 |
| 32 | iron_medium | 2467 | 1727 | 485 | 255 |
| 33 | line_dry | 443 | 308 | 90 | 45 |
| 34 | line_dry_in_shade | 96 | 71 | 15 | 10 |
| 35 | machine_wash_delicate | 177 | 130 | 31 | 16 |
| 36 | machine_wash_normal | 236 | 170 | 43 | 23 |
| 37 | machine_wash_permanent_press | 137 | 90 | 31 | 16 |
| 38 | natural_dry | 48 | 25 | 4 | 19 |
| 39 | non_chlorine_bleach | 640 | 451 | 119 | 70 |
| 40 | shade_dry | 238 | 152 | 57 | 29 |
| 41 | steam | 39 | 8 | 17 | 14 |
| 42 | tumble_dry_high | 48 | 23 | 21 | 4 |
| 43 | tumble_dry_low | 1348 | 940 | 273 | 135 |
| 44 | tumble_dry_medium | 571 | 387 | 140 | 44 |
| 45 | tumble_dry_no_heat | 72 | 43 | 23 | 6 |
| 46 | tumble_dry_normal | 565 | 392 | 114 | 59 |
| 47 | wet_clean | 242 | 149 | 73 | 20 |
| 48 | wring | 46 | 22 | 10 | 14 |

`clean_class_counts.csv` additionally includes original split object counts, per-split image counts, and group counts. `wash_subset_counts.csv` provides the same detailed fields for the 14 candidates.

## Pre-training recommendation

**YOLOv8n pretrained, 30 epochs, batch 16, imgsz 640, seed 42 remains a reasonable diagnostic baseline**, with early stopping patience 10 and the existing modest augmentation configuration. Use CUDA device 0; reduce batch to 8 if memory requires it. This configuration cannot solve annotation noise or lack of independent examples. Before treating performance as a downstream safety result, adjudicate the flagged main-subset labels and freeze a versioned, reviewed evaluation set. Any subsequent correction needs an explicit audit entry and regenerated label hashes/counts.

Use the clean data YAML and a new output directory. No following training command has been executed:

```bash
python code/perception/train_detector.py --data data/laundry_symbols_clean/data.yaml \
  --epochs 30 --batch 16 --imgsz 640 --seed 42 --device 0 \
  --output-dir runs/laundry_yolov8n_clean_baseline
```

When evaluating later, use `--data data/laundry_symbols_clean/data.yaml` and `--output-dir results/clean_baseline` for evaluation and prediction. The older `results/test_ground_truth.csv` belongs to the original split and must not be mixed with this clean split; the prediction script will export the new test GT in the new result directory. Tune/calibrate only on the clean validation partition. Use source-group-aware uncertainty intervals, not image-independent intervals over augmented variants.

## Reproduction and verification

```bash
python code/perception/find_near_families.py
python code/perception/verify_near_families.py
# source_group_links.csv freezes the reviewed links, including five manual conservative links.
# Use a nonexistent destination; the builder refuses to overwrite an existing dataset.
python code/perception/build_clean_split.py --data data/laundry_symbols_detection/data.yaml \
  --manifest results/dataset_audit/dataset_manifest.csv \
  --related-pairs results/source_group_links.csv --seed 42 \
  --output-dir data/laundry_symbols_clean --results-dir results --skip-grids
python code/perception/verify_clean_split.py
python code/perception/inspect_dataset.py --data data/laundry_symbols_clean/data.yaml \
  --output-dir results/clean_dataset_audit
```

The independent verification checks complete image membership, unchanged image hashes, label byte equality, object conservation, training coverage for all classes, and zero crossing of all identified group IDs. The full audit decodes every image and checks every annotation. Source images are hardlinked where supported (copied otherwise); do not edit either image set in place. Clean labels are separate files. Existing source directories were not edited or deleted.
