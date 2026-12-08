# Uncertainty-aware laundry load planning

**Can a planner use uncertain care-symbol predictions to reduce unsafe washing assignments while keeping loads and manual review manageable?** A missed “hand wash” symbol can change whether a garment belongs in a machine at all. An uncertain temperature limit can change which program a whole load can use. We study these decisions with two independent experiments for STAT UN3108 Applied Deep Learning and AI.

## Original paper and research extension

Geng et al. group garments with known materials. We reconstructed the eight-material compatibility graph from their Table 2. Its 12 incompatible pairs require at least four loads, and enumeration gives 36 distinct minimum-load partitions. The primary experiment adds uncertain care restrictions, simulated colors and cleaning preferences, program choices, and finite machine capacity. [Original paper](https://doi.org/10.2166/ws.2025.075) · [Reproduction and four-load certificate](docs/team_and_paper.md)

## Primary method · YOLOv8n detection and uncertainty-aware planning

1. **Detect care symbols.** The 49-class dataset has 5,626 training, 1,608 validation and 809 test images after keeping exact duplicates and audited source families together. Polygon labels were converted to enclosing boxes and the evaluation labels were frozen. The official 30-epoch YOLOv8n run used 640-pixel inputs, batch 16 and seed 42. The selected checkpoint was from epoch 17. [Integrity review](results/pretraining_integrity_report.md) · [Checkpoint and export registry](results/official_baseline/baseline_20261203_173607.json)
2. **Estimate image-level symbol presence.** Each image contributes one row per class with its maximum retained detection confidence. A missing detection has a zero raw score and a separate indicator. Four source-grouped validation folds supported calibrator selection. The frozen choices were logistic models for 30C and 40C and constant validation prevalence for DN_bleach. The planner retained raw scores for hand_wash and DN_wash. [Calibration protocol](docs/calibration_methods.md)
3. **Choose programs and pack loads.** The risk policy screens garment–program pairs using a capped sum of relevant restriction scores. The exact solver packs accepted garments by color, material compatibility, shared program and capacity six, minimizing simulated operating and cleaning-shortfall costs. Each policy sees the same baskets. The risk tolerance of 0.10 was selected on validation before held-out planning. [Frozen planner protocol](docs/planner_protocol.md)

## Primary results

On 809 held-out images the detector reached box precision **0.3659**, recall **0.3712**, mAP@50 **0.3384** and mAP@50:95 **0.1911**. Across 39,641 image–class observations, held-out Brier score improved for the three calibrated classes. For 30C it fell from 0.3411 to 0.2482. The constant DN_bleach model improved aggregate Brier from 0.2465 to 0.1425 while assigning the same probability to every image. [Held-out results and class-level metrics](docs/final_results.md)

Three seeds reused the 809 images in 216 simulated baskets, yielding **2,427 garment presentations**. “Unsafe” counts presentations assigned a machine program that breached a frozen care restriction. At the primary operating point:

| Policy | Unsafe / presented | Loads | Manual reviews | Safely machine-washed | Simulated cleaning shortfall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw risk | 225 (9.27%) | 947 | 717 | 1,485 | 176.55 |
| Calibrated risk | 171 (7.05%) | 947 | 717 | 1,539 | 202.35 |

That is 54 fewer unsafe assignments, **2.22 percentage points** overall or **24% relative to raw risk**, at an additional 25.80 units of simulated cleaning shortfall. The paired 95% panel-bootstrap interval for the reduction was 0.58 to 4.16 percentage points. Hard thresholding yielded 175 unsafe assignments. Its contrast with calibrated risk included zero. The raw/calibrated ordering reversed at tolerance 0.70. [Full comparison, sensitivity and intervals](docs/final_results.md)

## Post-hoc fixed-program control

We kept the calibrated planner’s garment-level review decisions and assigned every accepted item to a 30°C, bleach-free program. This reproduced every calibrated garment action and load partition at 0.10, including all 171 unsafe assignments. Conservative program choice explains the matched result. The control assumes the same deferrals and leaves the value of a stand-alone deferral rule unresolved. [Matched control, program counts and audit](results/posthoc_fixed_program/README.md)

## Supplementary baseline · ResNet18 four-label eligibility screening

The independent experiment converts detection annotations into four image-level targets (30C, 40C, hand_wash and DN_wash). A pretrained ResNet18 uses weighted binary cross-entropy and four sigmoid outputs. Validation supplies a shared temperature and label thresholds. The planner screens eligibility using the special-care scores and temperature evidence, then greedily groups accepted items with a common temperature, up to four per load. [Implementation and team handoff](experiments/washing_4label/INTEGRATION_HANDOFF.md)

The teammate’s historical Colab run reported best validation micro-F1 **0.4948** and test binary ECE **0.2092 → 0.1778** after temperature scaling. At risk limit 0.20, each of the 809 photos represented one simulated garment:

| Policy | Machine candidates | Manual reviews | False accepts / candidates | Loads |
| --- | ---: | ---: | ---: | ---: |
| Oracle | 518 | 291 | 0 / 518 (0%) | 130 |
| Deterministic | 602 | 207 | 188 / 602 (31.2%) | 151 |
| Raw | 342 | 467 | 92 / 342 (26.9%) | 86 |
| Calibrated | 120 | 689 | 37 / 120 (30.8%) | 30 |

Screening reduced absolute false accepts by referring many more photos for review. The false-accept rate among candidates rose. All recorded conflict graphs had zero edges, so load counts largely reflect capacity. [Recorded results and threshold sensitivity](docs/washing_four_label_experiment_results.md)

## What the experiments show together

Improved aggregate calibration can coexist with less informative individual scores, increased review, or more conservative programs. Each experiment needs its own coverage and cost measures to interpret its error counts. The two recognition targets (localized boxes and image-level labels), planner constraints, capacities, thresholds and denominators differ. These independent experiments support no head-to-head accuracy or planner ranking.

## Limitations

- The primary study uses 39 held-out source groups in eight source-disjoint panels. Panel resampling keeps repeated presentations together, but a few panels can drive the interval. Symbol charts can also contain mutually exclusive instructions. [Research audit](docs/final_research_audit.md)
- Both studies simulate washing. Primary violations measure disagreement with labels, and cleaning shortfall is a preference cost. Neither study measured garment damage or cleaning efficacy.
- The supplementary study recorded incomplete near-duplicate auditing and inspected test outcomes during development. Its original images, checkpoint and result ZIPs are external. The checked-in scripts reconstruct its workflow. The integration verified their tests and reviewed the recorded results without rerunning the Colab experiment. [Provenance](experiments/washing_4label/COLAB_WORKFLOW.md)

## Repository guide

| Location | Role |
| --- | --- |
| [code/perception](code/perception), [code/planning](code/planning), [code/evaluation](code/evaluation), [tests](tests) | Primary detector, calibration, graph and program optimization, audits and tests |
| [results](results), [docs](docs), [notebooks](notebooks) | Frozen primary configuration, compact research records, protocols and Colab handoffs |
| [experiments/washing_4label](experiments/washing_4label) | Independent ResNet18 implementation, tests, dependencies and Colab instructions |
| [code/compatibility_model.py](code/compatibility_model.py), [code/train.py](code/train.py) | Earlier structured-garment prototype with a pairwise MLP trained on synthetic data |
| [data](data), [poster](poster), [report](report) | Data access notes and course project materials |

## Reproducing each pipeline

For a data-free smoke check after editing source, run the repository [CI workflow](.github/workflows/ci.yml) or the unit tests below. Full numerical reproduction additionally needs the external data/checkpoints documented in each experiment's workflow.

**YOLO and planning.** From the repository root, set up Python 3.11 with the [CPU analysis dependencies and released input instructions](docs/reproduce_final.md). For detector and export tests, also install the [detector dependencies](requirements.txt). The material graph runs without an image dataset. The full artifact-backed checks use the external release in a sibling directory named `final_experiment`. Use a fresh output directory for each replay.

```sh
export PYTHONPATH="$PWD/code"
python -m unittest discover -s tests -v
python -m planning.paper_reproduction --output ../replayed-paper --figure
# RELEASE_DIR contains the original December 6 ZIPs plus extracted heldout/, design/ and planning/.
python -m planning.fixed_program_ablation --release "$RELEASE_DIR" --output ../replayed-control
```

For a planning replay from the released image–class table, follow the [frozen experiment commands](docs/reproduce_final.md). The [CUDA workflow](docs/colab_baseline.md) documents the original detector training. The [final results](docs/final_results.md) and [research audit](docs/final_research_audit.md) document the reported figures and decision examples; the presentation script is kept separately from this public repository.

**ResNet18 and eligibility screening.** In a separate Python environment, start at the repository root. Set `DATASET` to the unpacked four-label study’s YOLO-format dataset, including nested image and label directories. These commands run the available tests and convert annotations:

```sh
cd experiments/washing_4label
python -m pip install -r requirements.txt
python -m unittest discover -s . -p 'test_*.py' -v
python prepare_yolo_csv.py --dataset "$DATASET" --out data/processed
```

The [supplementary Colab workflow](experiments/washing_4label/COLAB_WORKFLOW.md) gives the training, temperature fitting, threshold evaluation, score export and planner commands in order. The documented planner uses capacity 4, risk limit 0.20 and evidence limit 0.50.

**Supplementary regression-test status.** The earlier 30°C/40°C assertion mismatch was corrected in commit [`a402801`](https://github.com/mcong-h/Deep-Learning-and-AI-Project/commit/a402801ec8beb81d9f2115fe4c549b99ccb21660). The test now expects the stricter 30°C program for an image annotated with both temperature maxima. Run the commands above or inspect the [repository CI checks](.github/workflows/ci.yml) for the latest test status; this statement does not claim that external Colab training was rerun.

## Contributions, data and references

Lydia Pan contributed the YOLO detector pipeline, calibration, material-graph reproduction, planning experiments, ablation and research audit. Team contributor `mcong-h` contributed the independent ResNet18 study, eligibility planner and Colab handoff. The earlier team proposal and synthetic prototype remain in the project history. [Initial research plan](docs/research_plan.md) · [Supplementary study overview](experiments/washing_4label/README.md)

Both studies credit the FormulaE workspace contributors for *Laundry Symbols v1* on Roboflow (CC BY 4.0). The primary study documents the changed split, polygon conversion and adjudicated evaluation labels. The supplementary study converts symbols to image-level targets. The repository license covers the code. [Data source, license and preparation](data/README.md) · [Code license](LICENSE) · [Geng et al.](https://doi.org/10.2166/ws.2025.075) · [Related work](docs/related_work.md)
