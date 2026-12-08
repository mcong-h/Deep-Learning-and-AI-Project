# Supplementary ResNet18 experiment: method, findings, and relationship to YOLO

**Scope:** This document records the independent four-label ResNet18 classification and eligibility experiment, and explains how its findings relate to the primary YOLO detection and optimization study. Its planner and metrics are not directly interchangeable with the primary pipeline.

## What we built
- Pretrained ResNet18 for four image-level washing symbols (`30C`, `40C`, `hand_wash`, `DN_wash`).
- Conversion of nested YOLO detection annotations to four multi-hot labels per image.
- Weighted BCE fine-tuning, early stopping, temperature scaling, validation-tuned per-class thresholds, F1 and ECE.
- A separate heuristic eligibility decision with manual review and a simple shared-temperature capacity packing routine.
- Four strategy comparisons and validation/test risk-threshold sensitivity.

Files live in this folder. The main repo's `code/` is an older synthetic-material MLP prototype and must not be confused with either final model.

## Model and evaluation results

| Quantity | ResNet18, new four-label dataset |
| --- | ---: |
| Train / validation / test photos | 5,626 / 1,608 / 809 |
| Best validation micro-F1 | 0.4948 |
| Test binary ECE raw / temperature-scaled | 0.2092 / 0.1778 |
| Raw test F1: 30C / 40C / hand wash / do not wash | 0.450 / 0.471 / 0.238 / 0.573 |

Planner, 809 photos as 809 simulated garments, `risk_limit=0.20`:

| Policy | Candidates | Manual review | Four-label false accepts | Loads (capacity 4) |
| --- | ---: | ---: | ---: | ---: |
| Oracle | 518 | 291 | 0 | 130 |
| Deterministic | 602 | 207 | 188 | 151 |
| Raw | 342 | 467 | 92 | 86 |
| Calibrated | 120 | 689 | 37 | 30 |

These are descriptive **four-label eligibility** outcomes, not damaged garments. Uncertainty screening reduces *absolute* errors in part by declining to process more images. Calibrated ECE improves, but the calibrated planner's accepted-set false-accept rate does not improve vs raw at the same heuristic limit.

## Contribution as an independent supplementary experiment

1. **Independent model family.** ResNet18 classifies an entire image, while YOLO locates symbols with bounding boxes.
2. **Method comparison.** The two approaches offer a potential recognition baseline and an independent sanity check that perception scores require careful downstream thresholds.
3. **Simple baseline.** Four-label capacity grouping highlights what a more complete material/cycle/bleach compatibility solver adds.
4. **Traceable contribution.** Teammates and reviewers can inspect our preprocessing, code, results and methodological caveats.

## Do NOT compare these metrics directly

- ResNet18 image-level F1 **cannot be numerically compared** with YOLO's box-level mAP.
- The YOLO planner's **violations / all presented items** is not our **false accepts / machine candidates**.
- The larger YOLO planner uses simulated material, color, temperature and bleach preferences plus a different capacity. Our baseline only considers four washing labels.
- Do not move a temperature value or fitted threshold from one model to the other. Their scores have different semantics.

## Optional fair perception benchmark (not yet executed)

Use the *same frozen underlying images* and same four **image-level presence** labels. Collapse YOLO detections to per-image per-label scores, defining how missed detections are handled. Evaluate both YOLO and ResNet18 on precision, recall, F1, Brier/ECE, per-class support and grouped source counts. If the ResNet18 split differs in underlying group assignment, retrain on the agreed group-disjoint split before making comparative performance claims.

A direct upstream planner comparison additionally needs consistent policies, fixed capacity, metadata, identical baskets and identical outcome denominators. This integration has **not yet been run**, and should not be claimed as a result.

## Relationship to the final project
- **Main method:** YOLOv8 detection, its own fitted calibration and the fuller material/color/program planning solver from the separate feature branch.
- **Baseline / supplementary:** ResNet18 recognition and four-label eligibility simulation.
- Present one coherent main set of numerical results from the chosen main pipeline; explain our baseline as a separate experiment.
- Keep source folders separate and merge only after code review. Neither pipeline needs to be deleted.

## Reproducibility and provenance
The scripts checked into GitHub were organized after the experimental Colab run, and some routines are simplified or have changed from the Colab originals. The original images, checkpoint and Colab result ZIPs were not committed. Thus this branch **describes and supports** the work, but is not itself proof of a byte-identical rerun or of improved real-world laundry safety.

See [COLAB_WORKFLOW.md](COLAB_WORKFLOW.md), [README.md](README.md) and [recorded results](../../docs/washing_four_label_experiment_results.md).
