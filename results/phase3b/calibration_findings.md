# Image-level symbol presence calibration

Each method was assessed on 1,608 validation images from 82 source groups. Each image received one prediction from its held-out outer fold for each eligible class and method. The three primary symbols were specified before detector training. These estimates use the CPU validation export. CUDA parity remains pending and the fitted calibrators are conditional.

The selected method reduced both proper scores for 30C, 40C, DN_bleach.

## Probability estimates

Lower Brier scores and log losses indicate better probability estimates. The intervals show the paired difference between the selected method and raw confidence, with negative values favoring the selected method.

| Class | Selected method | Brier, raw → selected | Brier difference [95% interval] | Log loss, raw → selected | Log-loss difference [95% interval] |
|---|---|---:|---:|---:|---:|
| 30C | Logistic | 0.2750 → 0.2438 | -0.0313 [-0.0881, +0.0234] | 1.5342 → 0.6865 | -0.8477 [-1.3965, -0.3730] |
| 40C | Logistic | 0.2769 → 0.2365 | -0.0405 [-0.0986, +0.0118] | 1.7548 → 0.6675 | -1.0873 [-1.7943, -0.4664] |
| DN_bleach | Fold prevalence | 0.2207 → 0.0969 | -0.1238 [-0.1914, -0.0454] | 0.9351 → 0.3451 | -0.5900 [-0.8286, -0.3191] |
| DN_wash | Raw | 0.0433 → 0.0433 | +0.0000 [+0.0000, +0.0000] | 0.1765 → 0.1765 | +0.0000 [+0.0000, +0.0000] |
| hand_wash | Raw | 0.0862 → 0.0862 | +0.0000 [+0.0000, +0.0000] | 0.5776 → 0.5776 | +0.0000 [+0.0000, +0.0000] |

The paired Brier intervals include zero for 30C and 40C, so the size and direction of these gains are uncertain across source groups.

The paired log-loss intervals fall below zero for 30C, 40C, DN_bleach.

For DN_bleach, the full-validation prevalence model gives every image the same probability. Logistic calibration improved both scores over fold prevalence in 2 of four folds. Selection required three.

## Reliability and ranking

| Class | Positive / negative groups | Observed prevalence | Mean score, raw → selected | ECE, raw → selected | Presence AP, raw → selected |
|---|---:|---:|---:|---:|---:|
| 30C | 39 / 43 | 43.59% | 24.63% → 44.83% | 0.2128 → 0.1328 | 0.6298 → 0.5310 |
| 40C | 28 / 55 | 39.49% | 23.16% → 40.05% | 0.2252 → 0.1128 | 0.5496 → 0.4689 |
| DN_bleach | 70 / 12 | 89.18% | 57.73% → 89.16% | 0.3145 → 0.0231 | 0.9697 → 0.8760 |
| DN_wash | 13 / 70 | 8.89% | 7.12% → 7.12% | 0.0279 → 0.0279 | 0.7153 → 0.7153 |
| hand_wash | 10 / 73 | 13.56% | 5.98% → 5.98% | 0.0758 → 0.0758 | 0.5987 → 0.5987 |

Pooled out-of-fold presence AP decreased for 30C, 40C, DN_bleach.

AP uses a single threshold per distinct score, including tied zero scores. Fold-specific calibrators can reorder observations across folds. Constant fold prevalence can also change the pooled ranking. These AP estimates measure image-level symbol presence.

## Images with no retained detection

The raw proxy assigns zero to all of these rows. Their annotated positives quantify how often that proxy misses a symbol. The selected probabilities below are means over the held-out folds.

| Class | Positive / missing images | Positive groups within subset | Observed prevalence | Selected mean probability | Brier, raw → selected | Log loss, raw → selected |
|---|---:|---:|---:|---:|---:|---:|
| 30C | 81 / 350 | 18 | 23.14% | 35.25% | 0.2314 → 0.2219 | 3.1973 → 0.6482 |
| 40C | 112 / 469 | 18 | 23.88% | 32.37% | 0.2388 → 0.2099 | 3.2992 → 0.6168 |
| DN_bleach | 5 / 26 | 3 | 19.23% | 89.21% | 0.1923 → 0.6482 | 2.6568 → 1.8394 |
| DN_wash | 4 / 967 | 2 | 0.41% | 0.00% | 0.0041 → 0.0041 | 0.0571 → 0.0571 |
| hand_wash | 40 / 914 | 6 | 4.38% | 0.00% | 0.0438 → 0.0438 | 0.6046 → 0.6046 |

DN_bleach had the largest gap after selection within the missing-detection subset. The model assigned 89.2% on average, while 5 of 26 images (19.2%) contained the symbol. These rows came from 11 source groups, including 3 with a positive image.

## Interpretation and uncertainty

- The target is annotated presence per validation image. All summary estimates weight images equally. Each of 5,000 bootstrap draws samples 82 whole source groups with replacement (seed 20261203). Every candidate uses the same draws. Percentile intervals condition on the fitted out-of-fold predictions, so variation from refitting, fold assignment and method selection falls outside their scope. Sparse positive or negative groups reduce interval stability.
- The validation partition also informed detector checkpoint selection. The same out-of-fold comparisons guided calibrator selection, so selected-method performance may be optimistic. Held-out test performance and downstream safety remain unassessed. The two washing symbols are secondary analyses. Rare temperature and cycle symbols remain exploratory.
- Ten fixed, equal-width bins cover [0, 1]. Each lower edge is inclusive and 1 belongs to the final bin. ECE weights absolute within-bin gaps by image count. The bin table includes empty bins. Small bin counts limit interpretation of the reliability diagrams.
- Binary log loss clips all methods to [1e-06, 0.999999]. Raw missed positives therefore contribute a large, clipping-dependent penalty. Brier and ECE use the original values. CPU-to-CUDA transfer depends on the separate inference parity check.

The class summary includes each eligible candidate. Fold metrics cover all observations, missing detections and retained detections. The interval table contains absolute Brier and log loss and paired differences against raw for each stratum.
