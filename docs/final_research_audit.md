# Research audit for the presentation

The frozen planning experiment used the validation-selected risk tolerance of 0.10 and six methods. The fixed 30°C, bleach-free comparison was requested after observing the calibrated policy's program choices on the held-out baskets. Its estimand is the effect of fixing the program **conditional on the calibrated policy's actual deferral decisions**. It cannot estimate the performance of a standalone policy that must decide which garments to accept.

**Post-hoc result.** With the calibrated review set held fixed, the original packing solver assigned the same 1,710 accepted garment presentations to the same 947 loads under the forced 30°C/no-bleach program. All 2,427 decision rows agreed, including reviews and load IDs; none of the 216 partitions differed. Thus, within this cohort at the primary tolerance, a fixed program fully reproduced the program-choice benefit. All 171 remaining violations involved hand-wash or do-not-wash restrictions. The [matched control report](../results/posthoc_fixed_program/README.md) gives the program distribution and every comparator.

## What each number measures

| Quantity | Data and denominator | Interpretation |
|---|---|---|
| Simulated unsafe washing | Frozen care labels and machine assignments, divided by all 2,427 presented garments | Raw risk violated at least one restriction on 225 presentations (9.27%). Calibrated risk did so on 171 (7.05%). Each presentation counts at most once. |
| Absolute change | 54 / 2,427 | A reduction of 2.22 **percentage points**. Rates are calculated before rounding. |
| Relative change | 54 / 225 | A **24.0% relative reduction** in violations compared with raw risk. It does not describe 24% of all presented garments. |
| Cohort | 809 unique test images in 39 source groups | Each image served as one simulated garment in each of three seeded scenarios. The resulting 2,427 presentations and 216 baskets share underlying images. |
| Work and coverage | Raw and calibrated each made 947 loads and sent 717 presentations (29.54%) to review | Both washed 1,710 presentations. Safe machine completions rose from 1,485 to 1,539. Manual interventions and subsequent outcomes of reviewed garments are unknown. |
| Cleaning trade-off | Shortfall penalty for simulated preferences on machine-handled garments | Raw 176.55 → calibrated 202.35, **an increase of 25.80 modeled units**. The load operating component fell from 956.41 to 947.00 units. Their combined modeled cost rose from 1,132.96 to 1,149.35. No cleaning efficacy, water use, or garment damage was measured. |
| Comparison with hard thresholds | Calibrated minus deterministic | −0.16 percentage points for violations (paired 95% interval −0.83 to +0.58) and +0.02 loads per basket (−0.08 to +0.13). These data leave the direction of the safety difference uncertain. |
| Sensitivity | Seven original risk tolerances | At 0.25, violations were 12.40% raw and 9.35% calibrated. At 0.70, the ordering reversed to 21.43% and 22.74%. The primary tolerance stays at 0.10. |

**How to read the interval.** The raw-to-calibrated reduction had a paired percentile 95% interval of 0.58 to 4.16 percentage points. Each bootstrap draw resamples eight entire source-disjoint panels, retaining their baskets, sources, repeated images, and both policies. The 5,000 draws approximate the resampling distribution. They do not add independent sources. Eight panels make the interval sensitive to which sources share a panel. The analysis conditions on this split, these three scenario seeds, the chosen costs, frozen policies and simulated metadata. It does not estimate transfer to new households, uncertainty from refitting, or the probability that calibration prevents physical damage.

## Recognition and data provenance

- The official checkpoint, frozen split manifest, ground-truth freeze, evaluation ledger and detection metrics matched their registered SHA-256 values. Repeated image hashes and allocation groups occur within one clean split each. The resulting image counts are 5,626 training, 1,608 validation and 809 test. Unrecognized source relationships can still exist.
- The 30-epoch YOLOv8n run used 640-pixel inputs, batch 16 and seed 42. The saved history identifies epoch 17 as the best validation mAP@50:95 epoch (.24344). The official held-out **box detection** scores were precision .365939, recall .371175, mAP@50 .338441 and mAP@50:95 .191096.
- Image-level scores are a different target: the presence of at least one annotated instance of a class. The audit checked all 39,641 image–class pairs, recomputed the reported Brier score, log loss, ECE and tied-score AP across 30 class/method/subgroup rows, and compared them with the original release.
- Proper scores improved in aggregate for all three primary classes. For 30C and 40C, Brier changed from .3411 to .2482 and from .2073 to .2007, respectively. The frozen DN_bleach model assigned the same 89.18% probability to every image. Its aggregate Brier improved (.2465 to .1425) while presence AP fell (.9098 to .8331). On the 33 images without a retained DN_bleach detection, 11 were positive and Brier worsened (.3333 to .5341). Aggregate accuracy alone does not establish individual ranking or safety.
- Detector checkpoint selection and calibration development used validation data. Held-out detection summaries had already been inspected. The original planning settings and simulator were committed before held-out planning at `5288ef0` and `a0e4e8f`; the original results are retained at `9271d89`. No new threshold or model was selected for this audit.

## Recheck

From the repository root with both original December 6 handoff archives and their extracted result directories under `$FINAL_EXPERIMENT`, use the following command. `$BASELINE` contains the official `results/` and `runs/` directories. Give the audit a new output filename.

```sh
python code/evaluation/audit_final_headlines.py \
  --final-experiment "$FINAL_EXPERIMENT" --baseline "$BASELINE" \
  --output headline_evidence.json
```

The JSON records archive member checks, split and cohort counts, independent cost and rate calculations, calibration checks and paired intervals. The fixed-program audit additionally compares control assignments and packing at the level of individual baskets.
