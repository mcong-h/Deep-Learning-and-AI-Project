# Fixed 30 °C, no-bleach control

Post-hoc comparison at the frozen main tolerance of 0.10. Each of 809 held-out images appears once per seed, giving 2,427 presentations in 216 baskets from eight source-disjoint panels. Every method receives the same simulated material, color and cleaning preferences.

| Method | Unsafe / presented | Deferred / presented | Safely washed / presented | Loads | Loads / basket | Preference shortfall¹ |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 171 (7.05%) | 717 (29.54%) | 1539 (63.41%) | 947 | 4.384 | 202.35 |
| calibrated | 171 (7.05%) | 717 (29.54%) | 1539 (63.41%) | 947 | 4.384 | 202.35 |
| raw | 225 (9.27%) | 717 (29.54%) | 1485 (61.19%) | 947 | 4.384 | 176.55 |
| hard | 175 (7.21%) | 744 (30.66%) | 1508 (62.13%) | 942 | 4.361 | 191.80 |
| oracle | 0 (0.00%) | 489 (20.15%) | 1938 (79.85%) | 1010 | 4.676 | 203.95 |

¹ Total normalized simulated preference penalty on machine-washed items. Each 10 °C below target costs 0.20 units and an omitted requested bleach treatment costs 0.25 units. Deferred items have unknown outcomes. A safe completion is a machine wash with zero recorded restriction violations.

## Program choices

Each cell gives loads / garment presentations. Bleach refers to the simulated additive.

| Method | 30 °C | 30 °C + bleach | 40 °C | 40 °C + bleach | 50 °C | 50 °C + bleach |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 947 / 1710 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| calibrated | 947 / 1710 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| raw | 862 / 1563 | 1 / 1 | 69 / 127 | 4 / 5 | 8 / 11 | 3 / 3 |
| hard | 912 / 1639 | 0 / 0 | 27 / 41 | 0 / 0 | 3 / 3 | 0 / 0 |
| oracle | 907 / 1767 | 8 / 10 | 77 / 132 | 4 / 8 | 11 / 18 | 3 / 3 |

## What the control tests

The control keeps each recorded calibrated review ID and reason. The raw method shared every review decision. A separate check recovers the same review set using the frozen no-evidence guard and the raw do-not-wash and hand-wash score sum. For accepted items, the control supplies exactly one program to the original exact solver, retaining its cost, capacity, material, color, sorting and tie rules. The scorer reads held-out annotations only after assignment. Historical arms are rescored from their recorded decisions.

Across 216 baskets, 0 fixed/calibrated load partitions differed, and 0 of 2,427 decision rows differed, including load numbering. At this operating point the fixed control reproduces the calibrated planner’s outcome. The observed advantage over raw is consistent with conservative program choice on the same accepted items. All 171 residual violations breach recorded hand-wash or do-not-wash restrictions. These results apply to the frozen scenarios and simulated preferences.

## Reproduction

Run from the repository root with the two original handoff ZIPs and their extracted planning, design and held-out folders under the sibling `final_experiment` directory. Python 3.10+ and the standard library suffice.

```sh
PYTHONPATH=code python3 -m planning.fixed_program_ablation --release ../final_experiment --output ../presentation_handoff/ablation
```

`audit.json` records source hashes and equivalence checks. `fixed_decisions.csv` contains one row per presentation, and `per_basket.csv` contains every method’s counts and modeled costs. `comparison.csv` and `program_use.csv` supply full-precision rates and denominators.
