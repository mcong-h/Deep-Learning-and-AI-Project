# Wash planner and validation freeze

## Decision and unit of analysis

A simulated basket contains up to twelve distinct care-label image IDs. Each ID stands for one hypothetical garment. Every method assigns each item to exactly one machine load or explicitly defers it for human handling. No method sees actual material, color, cleaning need, garment mass, damage, or human review outcomes. The experiment supplies simulated material, color, and cleaning preferences as known metadata. Ground-truth symbols are available to the oracle and outcome scorer only. Treat a machine violation as disagreement with a documented label restriction. Physical damage and cleaning effectiveness were not measured.

A photograph can show a chart, repeated garment labels, or mutually inconsistent symbols. The ground truth is presence anywhere in that image. When several temperature limits appear, the strictest applies. When any hand-wash or do-not-wash symbol appears, every machine program is prohibited. The scorer therefore measures safety relative to recorded image annotations, with the limitations of interpreting an image as one garment. A missing annotation is never verified permission from a manufacturer.

## Common actions and costs

- Programs are gentle, detergent-based machine washes at 30, 40, or 50 °C, each with optional oxygen bleach. Every program has the same gentle mechanical action and excludes drying, ironing, professional wet cleaning and wringing as separately optimized operations. Model 50 °C as a selectable intermediate setting in the simulation. These programs do not prescribe actual garment care.
- A 30 °C symbol rules out 40 and 50 °C. A 40 °C symbol rules out 50 °C. Either can share a 30 °C load. The exploratory 50/60/70/95 °C limits cannot bind in this program menu. No separate incompatibility is created by the exploratory agitation symbols. The setup assumes the common low-agitation cycle is adequate for this abstraction.
- Do-not-bleach rules out the additive for the whole load. Hand wash and do not wash prohibit routing the affected item to any machine program. A deferral leaves the item unprocessed. We do not credit a successful hand wash, dry clean, or manual decision without observing one.
- Each load has six equal garment slots, one color bucket, pairwise-compatible materials and one common program. Every method uses the eight-material Table 2 matrix from the paper reproduction. As conservative simulation assumptions, silk, wool, wool-polyester, and rayon in this study are limited to 30 °C without bleach. Other materials can use any temperature in the menu. Only whites have the bleach option. Material rules here do not purport to describe every real fabric or finish. [Geng et al., Table 2](https://doi.org/10.2166/ws.2025.075)
- A load costs 1.00, 1.09 or 1.20 normalized units at 30, 40 or 50 °C, respectively, plus 0.08 when bleach is used. Individual soft cleaning preferences incur 0.20 per 10 °C below target and 0.25 when a requested white brightening treatment is omitted. Preferences can be unmet even by the oracle because they cannot override material or label restrictions. These numbers encode a controlled cleaning–energy trade-off. They are separate from unsafe assignments and have no monetary or clinical interpretation.
- Among machine-eligible garments, minimize operating cost plus unmet preference costs exactly. Enumerate feasible same-color subsets of up to six garments and the cheapest common program for each, then use dynamic programming to partition the color group. Minimize total loads second. Equal-cost programs prefer lower temperature then no bleach. Remaining ties follow sorted garment IDs, subset size and lexicographic membership. An eligible item cannot be voluntarily deferred to save cost. A cold bleach-free policy can be safe for temperature and bleach yet fail to satisfy a cleaning preference or machine-wash exclusion.
- Operating cost and unmet machine-item preference cost exclude deferred items because their eventual treatment is unknown. Efficiency comparisons require the intake count, machine completion, successful completion and review burden alongside cost and load count. A method deferring everything can generate zero loads.

## Planning methods

| Method | Information and route to machine or review |
| --- | --- |
| Hard | Classify the five wash restrictions with class-specific, validation-selected thresholds on the retained maximum detector score. Prohibit programs that breach a positive class. |
| Selective | Begin from the same hard thresholds. For positive detector scores near their threshold, consider both possible class states. Defer if resolving any combination of ambiguous labels can change the eligibility of at least one candidate program. An ambiguous bleach score cannot trigger review on a garment with no bleach option. |
| Raw | For each candidate program, sum the raw detector scores for the restrictions it could violate. Permit the program only if the capped total is at most the selected tolerance. These scores are uncalibrated proxies. |
| Calibrated | Use the frozen selected score of each restriction in the same rule. Logistic models supply 30/40 °C, the full-validation constant 0.891791 supplies do-not-bleach, and unchanged raw scores supply do-not-wash and hand-wash. This mixed score is not a fully calibrated risk probability. |
| Oracle | Use the recorded ground-truth restriction set to test each candidate. Keep the same material, color, capacity, cost and preference rules. The oracle gives the lowest feasible operating-plus-preference cost for processing all annotation-eligible items. Other methods may incur fewer loads by deferring items or assigning prohibited programs. |
| Prevalence | Replace every image-derived class score with its full-validation positive fraction. Compute exactly the same capped sum, with no per-image detection or missingness signal. The calibrated and prevalence arms therefore use exactly the same do-not-bleach input. Differences can still arise from secondary-class scores, temperature models and image-informed missingness guards. |

The four image-informed methods share a missingness rule. If every relevant class has score zero, defer for lack of wash evidence. If neither temperature class was detected, restrict the garment to the 30 °C bleach-free program. If do-not-bleach was undetected, disable bleach. For remaining absent secondary classes the raw proxy is zero, so a missed special-care label can lead to an unsafe machine assignment. In the prevalence control, decisions use population scores and known metadata only. Applying a per-image missingness guard there would reintroduce image information. The oracle acts on annotations directly. These differences complicate attributing calibrated-versus-prevalence effects exclusively to temperature calibration.

Every machine program exposes do-not-wash and hand-wash. Heat above 30 and 40 °C additionally exposes the respective limit, while bleach exposes do-not-bleach. The uncertainty rule is the per-garment minimum of one and the sum of the corresponding marginals or proxies. For exact conditional marginals, this sum upper-bounds the probability of at least one violation without an independence assumption. Raw or mixed empirical inputs do not establish that bound on true risk. Co-occurring restrictions can make the sum conservative, and misspecification can make it overconfident. There is no product of independent probabilities, load-level joint-risk estimate or guaranteed safety level. Every load member must independently admit the common program.

## Validation choices

Planner settings derive only from the pinned 1,608-image, 82-source-group validation table and corresponding group-out-of-fold export. No detector inference, coefficient selection or calibrator fitting occurs here. Full-validation raw prevalence matches the definition used for the frozen do-not-bleach model. The hard thresholds maximize source-weighted F1 over observed positive retained scores; each group's image weights sum to one. Scores equal to the threshold count as positive. Numerically tied F1 values choose the lower, more restrictive threshold. For each class the selective half-width is the weighted 10th percentile of absolute distance to the threshold among detected validation rows, with a fixed quantile chosen in advance. The selective margin encodes ambiguity around a decision, not a calibrated posterior interval.

| Restriction | Hard threshold | Selective half-width | Full-validation prevalence |
| --- | ---: | ---: | ---: |
| 30 °C | 0.001513 | 0.001960 | 0.43595 |
| 40 °C | 0.022987 | 0.012410 | 0.39490 |
| Do not bleach | 0.001315 | 0.015600 | 0.89179 |
| Do not wash | 0.140718 | 0.082233 | 0.08893 |
| Hand wash | 0.052069 | 0.016666 | 0.13557 |

The common tolerance grid is 0.10, 0.25, 0.40, 0.55, 0.70, 0.85 and 0.95. The selection task uses the same two secondary raw OOF scores shared by the raw and calibrated methods. Treat their sum above tolerance as a predicted machine-wash exclusion, ignore temperature and bleach for this selection, and maximize balanced accuracy across true special-care and other items, with inverse group-size weights. Ties choose the stricter tolerance. The selected **0.10** yielded 0.86952 weighted balanced accuracy (0.86259 at 0.25). This prioritizes sorting special care and does not optimize the complete basket objective. At 0.10, the prevalence control's baseline special-care sum of 0.22450 forces universal deferral before inspecting any held-out result. Its per-machine and per-load fractions are undefined in this setting. Report the full grid including higher-coverage settings for comparison. Any historical checkpoint selection, calibration selection, or previous inspection of held-out detector summaries remains part of the research provenance.

## Reproduction and integration

From the repository root, use the official local validation archive layout below. The freeze command verifies both input SHA256 values before selection, produces the same configuration bytes across reruns on the project environment, and will not replace a different configuration. Use the full-precision JSON values for evaluation.

```sh
PYTHONPATH=code python -m planning.garment_planner freeze \
  --validation-table ../baseline_20261203_173607_validation/diagnostics/validation_image_class.csv \
  --validation-oof ../phase3b_analysis/validation_calibrated_oof.csv \
  --output ../final_experiment/design/planner_config.json
PYTHONPATH=code python -m planning.garment_planner plan \
  --basket basket.json --config ../final_experiment/design/planner_config.json --method calibrated
```

Frozen configuration SHA256 is `348667d06a3c586ba713748d33a690d9a70bfdd10911a781fb743c6030493d12`. The code exposes `Garment`, `plan_basket`, `violation_symbols`, `program_cost` and `preference_cost`. A basket JSON is an array of records. Each has a unique string `garment_id`, a paper material ID, `color` (white/light/dark), `preferred_temp` (30/40/50), `prefer_bleach` (boolean), a `truth` symbol array, and `raw` and `calibrated` maps keyed by `30C`, `40C`, `DN_bleach`, `DN_wash`, and `hand_wash`. For secondary classes, put the retained raw score into both maps. Oracle truth and score maps travel together for shared evaluation, and nonoracle decisions do not read truth. The output contains a list of loads with programs and garment IDs and a dictionary of deferred IDs and reasons. A downstream classifier can supply these five multilabel scores directly without converting them into the mutually exclusive attribute top label used in older prototypes.
