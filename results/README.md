# Result artifacts and provenance

This directory contains **both final experimental evidence and dated intermediate research artifacts**. Files from an early stage do not describe the status of the completed final model.

## Official final experiment

- [Final experiment comparison](final_experiment/main_comparison.csv): matched planning strategies at the validation-frozen risk limit
- [Program choices](final_experiment/program_use.csv) and [held-out class metrics](final_experiment/heldout_class_metrics.csv)
- [Frozen planner configuration](final_design/planner_config.json)
- [Fixed 30°C/no-bleach control](posthoc_fixed_program/README.md), including the released audit and comparisons
- [Official YOLO baseline registry](official_baseline/baseline_20261203_173607.json)
- [Final interpretation and limitations](../docs/final_results.md) and [independent research audit](../docs/final_research_audit.md)

Do not interpret simulated annotation violations as observed fabric damage or laundering performance. Some source images recur as simulated garment presentations.

## Frozen data integrity and data preparation

The split manifests, label freeze, dataset audits, hash records, and adjudication logs are intentional provenance materials. Do not remove or merge seemingly duplicate artifacts based on matching contents alone: files can represent separate stages referenced by code or verification tests. Training images and checkpoints are kept outside Git; see [reproduction instructions](../docs/reproduce_final.md).

## Historical, superseded development snapshots

The following files describe **November 2026 exploratory or local setup attempts**, not a failed final model:

- [`first_pass_summary.md`](first_pass_summary.md): initial audit before the data split was cleaned and the main detector was trained
- [`baseline_run_status.json`](baseline_run_status.json): stopped local Apple M1/MPS attempt, **not** the official GPU training result
- [`baseline_execution_environment.json`](baseline_execution_environment.json): local machine's environment and diagnostics, **not** the final CUDA environment
- [`ground_truth_metadata.json`](ground_truth_metadata.json): earlier prepared annotations, not the later 809-image frozen holdout

These records remain unchanged to preserve chronological experiment evidence. The final YOLO training completed separately using CUDA, as recorded in the official baseline registry; see the final results instead of these earlier status snapshots. Local computer troubleshooting and a stopped run do not imply incomplete final training.

## Repository roles

The primary YOLO detector, calibration, solver, and evaluation live in [`code/`](../code/). The ResNet18 four-label supplementary experiment lives in [`experiments/washing_4label/`](../experiments/washing_4label/). The two sets of image-level or box-level metrics, eligibility definitions, and planner capacities should not be treated as head-to-head comparable.
