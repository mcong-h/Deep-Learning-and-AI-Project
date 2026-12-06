# Held-out care recognition and simulated laundry planning

Frozen image-level calibration improved proper probability scores for the three primary classes. Under the validation-selected planning rule, it reduced unsafe washes relative to raw confidence at identical machine workload. The reduction came from using a conservative wash program. The calibrated planner performed similarly to hard thresholding.

## Held-out calibration

The accepted 32-image parity check had maximum confidence difference 0.000006139, zero presence flips and zero unmatched boxes. All 16 run checksums matched. The released bundle preserved the original fit, with the parity digest and release status added. Checkpoint SHA-256 is `d380d73cd260b399ebe0698102a22cda8fa9170f2ece2b248009aec30ef6e3e9`. The verified test exports and 809 frozen label files yielded 39,641 unique image–class rows from 39 allocation groups.

| Symbol | Brier, raw → frozen | Log loss, raw → frozen | ECE, raw → frozen | Presence AP, raw → frozen |
|---|---:|---:|---:|---:|
| 30C | .3411 → .2482 | 1.9986 → .6913 | .2925 → .0597 | .5537 → .5526 |
| 40C | .2073 → .2007 | 1.3994 → .5912 | .1595 → .1363 | .5475 → .5531 |
| DN_bleach | .2465 → .1425 | 1.0703 → .4665 | .2907 → .0587 | .9098 → .8331 |

All three paired source-group intervals favored frozen calibration for log loss. Only the 30C Brier difference excluded zero. Among missing detections, Brier improved for both temperatures. The bleach prevalence model assigned 89.18% to each image, including the 33 without a retained bleach-prohibition detection. Only 11 of those 33 contained the symbol, and subgroup Brier rose from .3333 to .5341. DN_wash and hand_wash retained raw confidence; 12 of 506 and 22 of 362 respective missing detections were annotated positive. The other 44 classes are exploratory and retain raw scores. A missing detection produces a zero raw proxy.

## Downstream experiment

The separate reproduction of Geng et al. found 12 material conflicts, a four-load minimum and 36 optimal material partitions. For the extension we retained the team's eight material identifiers, used the published matrix, and added simulated known colour, temperature and bleach preferences, a capacity of six, and a common exact minimum-cost packing solver. Matching colour, pairwise material compatibility and eligible programs constrain each load. A 30°C maximum permits a 30°C wash with a 40°C-rated garment. A bleach prohibition restricts the program. Hand-wash and do-not-wash labels exclude machine washing. Absolute detergent or energy consumption was not measured. [Geng et al.](https://doi.org/10.2166/ws.2025.075)

All strategies saw the same 216 baskets and 2,427 garment presentations over three seeds. The 809 source images were used once per seed. The main risk tolerance was 0.10. Risk-based decisions use a capped sum of scores for restrictions exposed by each garment's proposed program. The scores can be dependent and some are uncalibrated. This sum is a decision index; the study does not estimate an exact joint load-failure probability.

| Strategy | Unsafe / all presented | Loads / basket | Manual review | Safely machine-washed |
|---|---:|---:|---:|---:|
| Hard threshold | 175 (7.21%) | 4.36 | 30.66% | 62.13% |
| Selective | 139 (5.73%) | 3.99 | 39.80% | 54.47% |
| Raw risk | 225 (9.27%) | 4.38 | 29.54% | 61.19% |
| Calibrated risk | 171 (7.05%) | 4.38 | 29.54% | 63.41% |
| Oracle | 0 (0%) | 4.68 | 20.15% | 79.85% |
| Prevalence only | 0 (0%) | 0.00 | 100% | 0% |

Relative to raw risk, calibrated risk avoided 54 unsafe assignments, a reduction of 2.22 percentage points (paired 95% panel-bootstrap interval 0.58 to 4.16 points). Both made 947 loads and deferred the same 717 garment occurrences. Relative to hard thresholding, the difference was −0.16 points (−0.83 to +0.58), with +0.02 loads per basket (−0.08 to +0.13). Selective planning reduced violations relative to hard thresholding, alongside 9.15 percentage points more manual review. Deferrals count in every presented-garment denominator and receive no safe-completion credit.

**What drove the result.** Raw risk put 146 garment occurrences in warmer programs and nine in bleach programs. Calibrated risk washed all 1,710 machine-handled occurrences at 30°C without bleach. Its remaining 171 unsafe assignments were missed hand-wash or do-not-wash restrictions. The 54 fewer violations therefore do not establish a benefit over a fixed cold, bleach-free policy with the same deferral decisions. Simulated cleaning shortfall cost rose from 176.55 to 202.35 units. The objective rewards satisfying warmer and bleach preferences, so cold/no-bleach is feasible but not necessarily cheapest. These preferences model a trade-off; the image dataset supplies no evidence about their real-world value.

At tolerance 0.25, violations were 12.40% for raw and 9.35% for calibrated risk. At 0.70 the order reversed (21.43% and 22.74%). The calibrated bleach input equals the population control's constant at every tolerance. At 0.10 the prevalence control deferred everything; at 0.25 it deferred nothing and violated 20.15% of presented garments. These contrasts show sensitivity to the decision rule. They do not isolate a causal benefit of bleach calibration.

**Two decisions worth showing.** In basket `104729-00-003`, a simulated white cotton item had a true 30°C cap and no retained 30C detection. Raw risk scheduled 40°C; the frozen logistic model's missing-detection score led to a 30°C wash. In basket `104729-01-000`, both risk planners washed a hand-wash-only item at 30°C. A cold program cannot repair a missed machine-wash exclusion. Full image IDs, raw scores, selected scores and the oracle actions appear in `decision_examples.csv`.

## Limits for presentation

Held-out detection summaries had previously been inspected. Detector checkpoint selection and calibration development used validation data. The planner policies, thresholds, class set, scenario-generation rules and primary operating point were frozen before held-out planning. The paired intervals resample eight source-disjoint panels with all repeated uses together. With 39 source groups these intervals remain sensitive to the composition of a few panels. Multiple augmented images can describe the same source, and a symbol chart can depict mutually exclusive instructions. Metrics measure agreement with frozen annotations in simulated baskets. They do not measure garment damage, actual cleaning efficacy, real household manual work, or field safety.
