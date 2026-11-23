# Evaluation label adjudication — frozen before training

The existing 112 wash-symbol review crops and five prior correction recommendations were reviewed. Exactly one class ID was corrected, in validation: the visibly printed **95°C** symbol previously labeled **40C**. Its box coordinates were preserved. No training or test label was changed. No image or split membership changed, and the original Roboflow dataset and earlier detection-only prepared dataset were not modified.

The decision ledger is `evaluation_annotation_adjudication.csv` (117 rows). `evaluation_annotation_changes.json` records the exact old/new annotation line and file hashes. GT indices are zero-based. The four prior ironing/drying/wringing recommendations remain out of scope for this narrow washing-decision review.

Blurred, clipped, low-contrast and ambiguous symbols were retained. The known held-out `machine_wash_delicate` example showing a circle-in-square drying symbol remains flagged: the drying process modifier does not have an unambiguous exact replacement in the existing 49-class taxonomy. It was not mapped to a guessed class or deleted. This remains a limitation of that exploratory class's reported performance.

The correction changes validation support for 40C from 678 to **677** and for 95C from 63 to **64**. All other class counts are unchanged. Image/object totals remain train 5,626/34,806; validation 1,608/10,314; test 809/5,185. All 49 classes remain in the detector task.

`evaluation_label_freeze.json` stores the pre-training label hashes, split membership, class order, completed audit reference and predeclared evaluation settings. `frozen_baseline_labels.zip` preserves the exact label bytes, and `frozen_class_counts.csv` gives all 49 post-adjudication class counts. Freeze SHA-256:

`3137038f526db53ca1937f2e13bca48c376ef17dfaf9d0c52c015f96d8b0394b`

The previous `clean_split_verification.json` is historical pre-adjudication evidence; its statement that every prepared label is byte-identical to the earlier detection dataset is intentionally superseded for this single validation label. Its image/split leakage findings remain applicable. The prior full audit fingerprint is not presented as the fingerprint of the corrected labels; the freeze hash identifies this experiment.

Checkpoint selection uses validation mAP@50:95 (the pinned Ultralytics version's fitness). Held-out evaluation will use the selected checkpoint once, conf=0.001, NMS IoU=0.7 and max_det=1000. The separate research export retains candidates at the same low threshold and matches with confidence-ordered, same-class IoU≥0.5; high/low confidence cutoffs are 0.8/0.3. These settings were fixed before model results. No threshold or model choice will be tuned using test outcomes.

The main downstream candidates remain 30C, 40C and DN_bleach, conditional on label credibility. Other wash classes are exploratory because of limited independent source-group support. Hand-wash and do-not-wash remain relevant safety constraints despite their exploratory statistical status.

Any annotation issue found after inference must be documented as post-hoc analysis; it cannot change this baseline's frozen ground truth or silently replace its test results.
