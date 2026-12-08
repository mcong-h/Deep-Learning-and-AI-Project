# Four-label washing study — exploratory findings (December 2026)

Source: Colab run outputs supplied during project development. These are measured outputs, not independently re-executed repository benchmarks.

## Perception and calibration
- Final dataset: train 5,626 / validation 1,608 / test 809 annotated photographs. Twenty training photos lacking corresponding annotation files were excluded.
- Labels: `30C`, `40C`, `hand_wash`, `DN_wash`; positives in train: 2,334 / 2,124 / 735 / 599.
- Four-output pretrained ResNet18, class-weighted BCE, partial freezing, augmentation, early stopping. Best validation micro-F1 **0.4948** (epoch 6); early stopped at epoch 10.
- Temperature **3.5361**; validation unweighted BCE **0.8285 → 0.5406**; test binary ECE **0.2092 → 0.1778**.
- On test: raw/tuned F1: 30C **0.450/0.603**; 40C **0.471/0.483**; hand_wash **0.238/0.204**; DN_wash **0.573/0.393**. Tuned precision/recall: hand_wash **0.123/0.598**; DN_wash **0.274/0.691**.
- Tuned F1 uses calibration **and** validation-derived thresholds; any gains should not be attributed to calibration alone.

## Photo-level planner comparison, risk limit 0.20

| Method | Machine-wash candidates | Manual review | Grouped loads (capacity 4) | False accepts under four-label rules | False accepts among candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Oracle | 518 | 291 | 130 | 0 | 0.0% |
| Deterministic | 602 | 207 | 151 | 188 | 31.2% |
| Raw uncertainty | 342 | 467 | 86 | 92 | 26.9% |
| Calibrated uncertainty | 120 | 689 | 30 | 37 | 30.8% |

All runs had **0 incompatibility graph edges**. Group counts largely reflect the capacity assumption, not demonstrated benefits from graph coloring.

## Calibrated risk-threshold sensitivity
Validation (1,608): risk limit 0.05 → 15 candidates, 0% unsafe among them; 0.10 → 92, 7.6%; 0.15 → 221, 8.1%; 0.20 → 370, 7.8%.

Test (809): risk limit 0.10 → 21 candidates / 8 false accepts (38.1%); 0.20 → 120 / 37 (30.8%).

**Interpretation:** Better-calibrated marginal scores do not automatically yield better decisions. Manual review and unsafe acceptance must be evaluated together. Validation/test differences are large; the screening threshold did not generalize reliably.

## Explicit limitations
- `unsafe` means wrong *automatic machine-wash eligibility* under the four observed label categories; not actual garment damage or verified pairwise incompatibility.
- Individual photographs are stand-ins for hypothetical garments.
- `risk_limit` is a threshold on maximum hand-wash / do-not-wash marginal prediction score, **not** a learned probability of physical damage.
- The model does not cover fabric color, material, cycle restrictions, missing symbols, or actual washing outcomes.
- Original image groups / visual near-duplicates were not comprehensively audited, and the test split has been inspected during development.
- Data and trained checkpoints intentionally remain outside Git; do not claim repository code reproduces reported numerical scores without supplying those external artifacts.
