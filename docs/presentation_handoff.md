# Uncertainty-aware laundry load planning

A 9-minute 35-second research presentation with 25 seconds in reserve. Each time range is cumulative. The official detector run is `baseline_20261203_173607`.

## Result to carry into the room

At the validation-selected tolerance of 0.10, calibrated scores reduced annotated violations from 225 to 171 among 2,427 presentations. The reduction was 24% relative (54/225), or 2.22 percentage points (54/2,427), with exactly the same 947 loads and 717 deferrals. A post-hoc fixed 30°C, bleach-free policy with the same deferrals reproduced every calibrated assignment. The comparison with hard thresholding remained uncertain.

## Timed slide structure

| Slide | Time | Topic |
|---|---|---|
| 1 | 0:00–0:35 | Can care-label scores guide a wash decision? |
| 2 | 0:35–1:20 | Four loads for eight materials |
| 3 | 1:20–2:15 | Keeping related label images together |
| 4 | 2:15–3:30 | What a detector score means on one image |
| 5 | 3:30–4:40 | How a garment gets a program |
| 6 | 4:40–5:55 | Planning results on the same 216 baskets |
| 7 | 5:55–7:00 | A fixed cold wash explains the main result |
| 8 | 7:00–7:55 | The comparison changes with risk tolerance |
| 9 | 7:55–8:55 | A missed temperature cap and a missed hand-wash label |
| 10 | 8:55–9:35 | What the experiment establishes |

## 1. Can care-label scores guide a wash decision? · 0:00–0:35

**On screen.** Open with the raw and calibrated violation counts. Give the audience the intake denominator and the matched workload.

**Speaker notes**

Imagine choosing a wash program when the detector misses a care symbol. Can its confidence help us respect the label while keeping the same number of loads? In our simulation, the answer depended on which policy we compared it with. At the validation-selected tolerance, the raw-score planner made 225 unsafe assignments. The calibrated planner made 171, with the same 947 loads and 717 reviews. Here, “unsafe” means a machine program violated a frozen annotation.

Evidence · [Prespecified six-policy comparison](../results/final_experiment/main_comparison.csv) · [Held-out scenario and inference design](final_experiment_design.md)

## 2. Four loads for eight materials · 0:35–1:20

**On screen.** Point to silk, cotton linen, polyester and pure wool. Each conflicts with the other three.

Use `paper/material_graph.png` from the [original archive](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view). The [team handoff](https://drive.google.com/drive/folders/1gbjFnMeiRXlRMxQA9NTIso_Xk2dAOuEA) includes the same figure under `presentation/figures/`.

**Speaker notes**

Geng and colleagues grouped 132 garments into eight material types. We transcribed the 28 pair rules in Table 2. The 12 forbidden pairings form the edges. Each color in the graph represents a washing load. Four mutually conflicting materials require four loads. Exhaustive search found 36 distinct four-load partitions, including the published Figure 6 grouping. That reproduces the material result. Our extension asks how to choose a common program when a garment’s care label has to be read from an image.

Evidence · [Material graph reconstruction and original partition](team_and_paper.md) · [Geng et al., Table 2 and Figure 6](https://doi.org/10.2166/ws.2025.075)

## 3. Keeping related label images together · 1:20–2:15

**On screen.** Show the group-level split beside precision, recall and mAP. Identified source groups were kept intact before detector training.

| Partition | Images | Source groups |
|---|---|---|
| Train | 5,626 | 241 |
| Validation | 1,608 | 82 |
| Held-out test | 809 | 39 |

| Held-out box metric | Value |
|---|---|
| Precision | 0.3659 |
| Recall | 0.3712 |
| mAP50 | 0.3384 |
| mAP50–95 | 0.1911 |

The held-out total was 5,185 annotated objects in 809 images. One printed 95°C icon, formerly labeled 40°C in validation, was corrected before the evaluation labels were frozen.

**Speaker notes**

The original split placed two exact duplicate pairs across partitions. Also, 379 of 383 filename families spanned splits. Rotated or noisy variants of the same label could otherwise appear in both training and testing. We grouped normalized filenames, exact duplicates and verified image links before splitting. All 362 identified groups stayed intact. The groups are source proxies, and undiscovered relationships can remain.

We trained YOLOv8n on 49 symbol classes for 30 epochs and selected epoch 17 on validation. On the held-out images, precision was 0.366 and recall was 0.371. The modest recall matters because an undetected restriction can change a wash decision.

Evidence · [Original and grouped split audit](../results/pretraining_integrity_report.md) · [Pre-training evaluation-label adjudication](../results/evaluation_adjudication_report.md) · [Official YOLOv8n checkpoint and metrics](../results/official_baseline/baseline_20261203_173607.json) · [Frozen detector registry](../results/official_baseline/baseline_20261203_173607.json) · [Dataset attribution and preparation](../data/README.md)

## 4. What a detector score means on one image · 2:15–3:30

**On screen.** Use the primary-class reliability figure. Highlight the single frozen point for do-not-bleach and the temperature estimates when no box was retained.

Use `heldout/figures/primary_reliability.png` from the [original archive](https://drive.google.com/file/d/1GpDCtLBnMCdyTIdqWqJEPVKnLeRDHoZ5/view). The [team handoff](https://drive.google.com/drive/folders/1gbjFnMeiRXlRMxQA9NTIso_Xk2dAOuEA) includes the same figure under `presentation/figures/`.

| Symbol | Brier, raw → frozen | Log loss, raw → frozen | ECE, raw → frozen | Presence AP, raw → frozen |
|---|---|---|---|---|
| 30°C | .3411 → .2482 | 1.9986 → .6913 | .2925 → .0597 | .5537 → .5526 |
| 40°C | .2073 → .2007 | 1.3994 → .5912 | .1595 → .1363 | .5475 → .5531 |
| Do-not-bleach | .2465 → .1425 | 1.0703 → .4665 | .2907 → .0587 | .9098 → .8331 |

Smaller Brier, log loss and ECE indicate better probability estimates. Larger AP indicates better ranking. All three source-group intervals favored frozen log loss. Only the 30°C Brier difference excluded zero. Among the 33 missing do-not-bleach detections, 11 were positive. Assigning all 33 the constant raised their Brier from .3333 to .5341.

**Speaker notes**

For each image and class, we keep the largest retained box confidence after suppression. If YOLO returns no box, the raw score is zero. The target is whether any frozen annotation contains that symbol. Of 157 test images with no 30°C detection, 56 actually contained it.

We compared raw scores, a constant prevalence, logistic calibration with a separate missing-detection term, and isotonic calibration when group support allowed. Four grouped validation folds selected logistic models for 30°C and 40°C, a constant 0.8918 for do-not-bleach, and raw scores for do-not-wash and hand-wash. All three primary classes improved on Brier and log loss. For 30°C, Brier fell from .3411 to .2482. The bleach constant also erased ranking information and worsened Brier on images with no bleach detection.

Evidence · [Candidate models and group-fold selection](calibration_methods.md) · [Held-out calibration summary](final_results.md) · [Held-out class-level proper scores, ECE and AP](../results/final_experiment/heldout_class_metrics.csv)

## 5. How a garment gets a program · 3:30–4:40

**On screen.** Walk through a 40°C, bleach-free candidate. Then show how feasible garments are packed into loads.

**Decision rule.** For each garment and candidate program, cap the sum of exposed restriction scores at 1. Add hand-wash and do-not-wash for every program, 30°C above 30°C, 40°C above 40°C, and do-not-bleach when bleach is used. A garment with no detected relevant class goes to review. Missing both temperature detections restricts it to cold/no-bleach, and a missing bleach-prohibition detection disables bleach. These guards apply to the four image-informed methods.

**Speaker notes**

We treat each image as one simulated garment. Material, color and cleaning preferences are generated once and shared by all strategies. Each candidate program must pass a garment-level rule. For a 40°C wash without bleach, add the scores for a 30°C ceiling, hand-wash and do-not-wash. At the main tolerance, the sum must be at most 0.10. The sum gives a decision index. The inputs can be dependent and two remain raw, so 0.10 does not guarantee a 10% violation rate.

The planner defers an item if no program qualifies. Across eligible items, it minimizes operating cost plus penalties for missing a preferred temperature or bleach treatment. A load has at most six garments, one color, compatible materials and one common program. The exact solver breaks cost ties by load count.

Evidence · [Frozen constraints, costs and thresholds](planner_protocol.md) · [Held-out scenario and inference design](final_experiment_design.md)

## 6. Planning results on the same 216 baskets · 4:40–5:55

**On screen.** Read the raw and calibrated rows first. Use the hard-threshold and selective rows to show the difference between safety and coverage.

Use `planning/planning_table.png` from the [original archive](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view). The [team handoff](https://drive.google.com/drive/folders/1gbjFnMeiRXlRMxQA9NTIso_Xk2dAOuEA) includes the same figure under `presentation/figures/`.

**Policies.** Hard uses class-specific thresholds. Selective reviews cases near a threshold when ambiguity changes eligibility. Raw and calibrated use the same score-sum rule. Oracle sees the annotations. Prevalence replaces image information with five validation rates. A deferred item stays in the denominator and earns zero safe-completion credit.

**Speaker notes**

Each of 809 images appears once per seed across three basket assignments. With raw scores, 9.27% of presentations had an unsafe assignment. With frozen scores, 7.05% did. That is 54 fewer, or 24% of the original 225 and 2.22 percentage points of all presentations. Both policies produced 947 loads and deferred the same 717 items. Safe machine completion rose from 61.19% to 63.41%.

The paired 95% interval for the reduction was 0.58 to 4.16 points. Against hard thresholding, calibrated minus hard was −0.16 points, with an interval from −0.83 to +0.58. Selective review caught more uncertainty but sent 39.80% to review. The oracle reviewed annotated exclusions. The prevalence-only control reviewed every item, so it completed none.

Evidence · [Prespecified six-policy comparison](../results/final_experiment/main_comparison.csv) · [Paired interval audit](final_research_audit.md) · [Held-out scenario and inference design](final_experiment_design.md)

## 7. A fixed cold wash explains the main result · 5:55–7:00

**On screen.** Use the saved program counts and the separately labeled post-hoc control. Compare machine assignment, review and the modeled cleaning preference cost.

|  | Raw risk | Calibrated risk | Fixed cold (post hoc) |
|---|---|---|---|
| Unsafe / 2,427 | 225 | 171 | 171 |
| Safe machine completions | 1,485 | 1,539 | 1,539 |
| Sent to review | 717 | 717 | 717 |
| Machine loads | 947 | 947 | 947 |
| Preference shortfall | 176.55 | 202.35 | 202.35 |

Preference shortfall is the sum of simulated penalties on machine-handled items. The control supplies only cold/no-bleach to the same solver after preserving the review set.

**Speaker notes**

The calibrated planner chose 30°C without bleach for all 1,710 machine-handled occurrences. Raw scores admitted 146 warmer assignments and nine with bleach. The calibrated planner’s 171 remaining violations all involved a hand-wash or do-not-wash restriction.

We ran a post-hoc control. We kept the same review decisions, restricted the other items to 30°C without bleach and ran the same exact packing solver. All 2,427 action rows matched the calibrated decisions, including load membership. Every one of the 216 load partitions matched.

The warmer and bleach preferences have a price in this simulation. Unmet-preference cost rose from 176.55 to 202.35, or 25.80 normalized units. The dataset never measured actual cleaning outcomes.

Evidence · [Machine program counts](../results/final_experiment/program_use.csv) · [Prespecified six-policy comparison](../results/final_experiment/main_comparison.csv) · [Post-hoc replay, exact comparisons and hashes](../results/posthoc_fixed_program/audit.json)

## 8. The comparison changes with risk tolerance · 7:00–7:55

**On screen.** Read the two named tolerances aloud. The graph traces changes in safety, loads and review across all seven settings.

Use `planning/safety_efficiency.png` from the [original archive](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view). The [team handoff](https://drive.google.com/drive/folders/1gbjFnMeiRXlRMxQA9NTIso_Xk2dAOuEA) includes the same figure under `presentation/figures/`.

**Speaker notes**

Validation selected 0.10 using the ability to detect machine-wash exclusions. We also evaluated all seven prespecified tolerances. At 0.25, the violation rates were 12.40% for raw and 9.35% for calibrated. At 0.70 the ordering reversed. Raw was 21.43%, calibrated 22.74%. The prevalence-only control moved from universal review at 0.10 to zero review and 20.15% violations at 0.25. Greater coverage can expose more prohibited machine washes. These comparisons limit what we can claim about a general benefit from calibration.

Evidence · [Prespecified sensitivity results](final_research_audit.md) · [Frozen constraints, costs and thresholds](planner_protocol.md)

## 9. A missed temperature cap and a missed hand-wash label · 7:55–8:55

**On screen.** Use the first saved example in each category. Give the raw decision, frozen decision and annotation-based reference for each.

**Speaker notes**

In basket 104729-00-003, a simulated white cotton garment carried a 30°C ceiling. YOLO missed it and assigned a raw score of zero. The frozen logistic model assigned 0.2594 on a missing detection. At tolerance 0.10, that was enough to rule out 40°C. Raw chose 40°C. Calibrated and oracle chose 30°C, both without bleach.

In basket 104729-01-000, a simulated dark cotton-linen garment had a hand-wash annotation. Both risk methods gave hand-wash a zero score and assigned a 30°C machine wash. The oracle deferred it. A cooler program can respect a temperature ceiling while still violating the instruction to hand-wash.

Evidence · [Decision examples in the final findings](final_results.md)

## 10. What the experiment establishes · 8:55–9:35

**On screen.** Close on the narrow conclusion and identify what new observations would test it. The remaining 25 seconds are a speaking buffer.

**Speaker notes**

Calibrating image scores improved probability estimates and changed which programs the planner allowed. At the main setting, the gain over raw scores came from using a conservative program. Hard thresholding had similar observed safety, and fixed cold with matched deferrals reproduced the calibrated result.

Only eight source-disjoint panels underlie the planning intervals. Earlier detector summaries had already been inspected. Photos can be symbol charts, and several images can represent one source. Material, basket membership and preferences were simulated. A next test would use unique garments with verified care instructions and measure cleaning and damage after real washes, alongside the cost of human review.

Evidence · [Held-out scenario and inference design](final_experiment_design.md) · [Paired interval audit](final_research_audit.md) · [Post-hoc replay, exact comparisons and hashes](../results/posthoc_fixed_program/audit.json)

## Figures and reproducibility

The four talk figures and one optional companion are available in the presentation handoff under `presentation/figures/`. Its `sources.csv` contains the source archive member and SHA-256 for each figure. [Team Drive handoff folder](https://drive.google.com/drive/folders/1gbjFnMeiRXlRMxQA9NTIso_Xk2dAOuEA)

- `material_graph.png` — Slide 2, conflict edges and one optimal coloring. Original archive member `paper/material_graph.png`. [Download archive](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view)

- `primary_reliability.png` — Slide 4, observed presence versus predicted score. Original archive member `heldout/figures/primary_reliability.png`. [Download archive](https://drive.google.com/file/d/1GpDCtLBnMCdyTIdqWqJEPVKnLeRDHoZ5/view)

- `planning_table.png` — Slide 6, six policies at tolerance 0.10. Original archive member `planning/planning_table.png`. [Download archive](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view)

- `safety_efficiency.png` — Slide 8, seven prespecified tolerances. Original archive member `planning/safety_efficiency.png`. [Download archive](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view)

- `planning_comparison.png` — Optional slide 6 companion for absolute, panel-resampled intervals. Original archive member `planning/planning_comparison.png`. [Download archive](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view)

## Questions after the talk

**How was risk tolerance chosen?** We maximized source-weighted balanced accuracy for detecting special-care exclusions on validation across seven tolerances. The winner, 0.10, was frozen before held-out planning. Earlier detector summaries on these images had already been inspected.

**What does the interval describe?** Each of 5,000 bootstrap draws resampled eight whole panels, retaining all related sources, repeats, baskets and paired policies together. With 39 test source groups and eight panels, the interval is sensitive to panel composition. It is conditional on this model and simulation.

**What is the evidence for cleaning or damage?** The annotations supply the wash restrictions. The experiment simulates material, color, capacity, preferences, costs and baskets. Evidence on physical garment damage, cleaning efficacy or real review labor would require new observations.
