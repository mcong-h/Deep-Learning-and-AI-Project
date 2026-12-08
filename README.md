# Uncertainty-Aware AI Laundry Load Planning

**Applied Deep Learning and AI — Fall 2026**

## Overview

This project studies what happens when imperfect AI recognition is used to make downstream laundry decisions. We recognize care-label washing symbols with a multi-label image classifier, calibrate its scores, and compare how different decision policies screen garments for automatic machine washing and organize accepted garments into loads.

Our research question is:

> **Can accounting for care-label recognition uncertainty reduce unsafe automatic washing decisions without sacrificing too much automation efficiency?**

Unlike a classifier-only project, we measure both perception quality and the consequences of decisions made from its predictions.

## Current Scope

The implemented experiment considers **four washing labels**:

| Label | Interpretation in our simplified planner |
| --- | --- |
| `30C` | Machine-wash candidate, maximum 30°C |
| `40C` | Machine-wash candidate, maximum 40°C |
| `hand_wash` | Excluded from automatic machine washing |
| `DN_wash` | Excluded from automatic water washing |

The current system **does not** infer material, color, cycle restrictions, or physical garment damage. The results are a *four-label washing-eligibility simulation*, not a real-world guarantee of safe co-washing.

## End-to-End Pipeline

```text
Care-label photo
       |
       v
Pretrained ResNet18 (four independent sigmoid outputs)
       |
       +--> Raw label scores
       |
       +--> Temperature scaling --> Calibrated scores
                                       |
                                       v
                      Washing-eligibility / risk screening
                            |                   |
                            v                   v
                    Automatic candidates    Manual review
                            |
                            v
                 Shared program + capacity constraints
                            |
                            v
                        Washing loads
                            |
                            v
            Safety–automation–efficiency evaluation
```

**Recognition.** We fine-tune a pretrained ResNet18 using class-weighted binary cross-entropy, partial layer freezing, mild augmentation and early stopping.

**Calibration.** We fit a temperature using the validation split and compare raw and calibrated confidence estimates.

**Planning.** We use washing-label rules and heuristic risk/evidence thresholds to determine which *simulated garments* can be automatically assigned to a machine-wash load. We refer other cases for manual review. Accepted candidates are grouped with a maximum of four per load.

**Evaluation.** We compare an oracle (ground-truth labels), a deterministic prediction policy, raw-score uncertainty screening and calibrated-score uncertainty screening.

## Dataset

The source dataset contains 49 care-symbol classes in YOLO annotation format. We convert its bounding-box labels to **image-level, multi-hot labels** for the four washing instructions above.

| Split | Images |
| --- | ---: |
| Train | 5,626 |
| Validation | 1,608 |
| Test | 809 |

Twenty training images without matching annotation files were excluded. Positive training image counts for `30C`, `40C`, `hand_wash` and `DN_wash` are 2,334, 2,124, 735 and 599, respectively. These counts can include augmented images and do not imply independent original photographs.

**The raw dataset, image files and trained model checkpoints are not included in this repository.**

## Key Experimental Results

### Recognition and calibration

- Best validation **micro-F1: 0.4948** (epoch 6).
- Validation BCE before / after temperature scaling: **0.8285 / 0.5406**.
- Test binary ECE before / after temperature scaling: **0.2092 / 0.1778**.
- Test raw F1 for `DN_wash`: **0.573**; `hand_wash`: **0.238**.

Temperature scaling improved the measured probability calibration, but not every label's threshold-tuned F1 improved.

### Planning comparison (809 test images, risk limit 0.20)

| Policy | Automatic candidates | Manual reviews | Simulated loads | False accepts under four-label rules | False-accept rate among candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oracle | 518 | 291 | 130 | 0 | 0.0% |
| Deterministic | 602 | 207 | 151 | 188 | 31.2% |
| Raw uncertainty-aware | 342 | 467 | 86 | 92 | 26.9% |
| Calibrated uncertainty-aware | 120 | 689 | 30 | 37 | 30.8% |

**Main finding:** improved confidence calibration **did not automatically translate into safer downstream decisions** under the same screening thresholds. Raw uncertainty screening reduced the observed false-accept rate relative to the deterministic baseline, at the cost of additional manual reviews.

On validation, calibrated screening at risk limit 0.20 accepted 370 / 1,608 images with a 7.8% false-accept rate among candidates; on test, it accepted 120 / 809 with a 30.8% rate. This difference highlights limited robustness of the current screening policy. Additional risk-limit sensitivity results are documented in [experiment results](docs/washing_four_label_experiment_results.md).

**How to interpret these metrics:** “False accept” means an image was accepted as a machine-wash candidate despite its *annotated four-label restrictions*. It is **not** a measured probability of physical garment damage. Each care-label photo is treated as one hypothetical garment for the grouping simulation.

## Repository Structure

- [`experiments/washing_4label/`](experiments/washing_4label/) — Current experimental four-label ResNet18 training, calibration, inference and simplified planner implementation, with usage instructions and tests.
- [ResNet18 Colab workflow](experiments/washing_4label/COLAB_WORKFLOW.md) — Dataset conversion, training, calibration, evaluation, prediction export, planner sensitivity tests and backups.
- [YOLO–ResNet18 integration handoff](experiments/washing_4label/INTEGRATION_HANDOFF.md) — Interface notes, comparable metrics and suggested main-method versus baseline presentation.
- [`docs/washing_four_label_experiment_results.md`](docs/washing_four_label_experiment_results.md) — Recorded experimental metrics and caveats.
- [`docs/related_work.md`](docs/related_work.md) — Literature review.
- [`docs/research_plan.md`](docs/research_plan.md) — Earlier broader research plan.
- [`code/`](code/) — Earlier synthetic structured-garment and compatibility-MLP prototype; **not** the current ResNet18 pipeline.

The current experiment's step-by-step commands and required CSV schema are in [the experiment README](experiments/washing_4label/README.md). External training images, checkpoints and Colab-generated results are required to reproduce the reported numerical run. The organized GitHub scripts have not yet been independently rerun end-to-end from a fresh checkout.

## Limitations and Next Steps

- Only four washing labels are modeled. Missing labels, color, material, delicate-cycle restrictions and real washing conditions are not resolved.
- All reported incompatibility graphs had **zero edges** within the current simplified label constraints. The demonstrated grouping is mainly **capacity-constrained batching**, not evidence of improvements from complex graph coloring.
- The risk limit is a heuristic threshold on predicted safety-related labels, **not** a calibrated probability of garment damage.
- We have not fully ruled out visually similar or augmented images across data splits; the test set has been inspected during iterative development.
- Future work includes more complete garment constraints, a richer compatibility model, independent-image evaluation and validation of real-world decision outcomes.

## Related Work

This work combines research on care-symbol recognition, laundry sorting and optimization, and confidence calibration / selective prediction. See [related work](docs/related_work.md).

## Project Status

**Working experimental prototype:** recognition, calibration, four-label eligibility screening, capacity-constrained grouping, and exploratory evaluation have been implemented and run in Colab. The current repository contains an organized implementation and recorded results, with the data and checkpoint kept outside Git.
