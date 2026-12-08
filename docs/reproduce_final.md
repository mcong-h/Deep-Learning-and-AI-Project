# Reproduce the frozen final experiment

Use Python 3.11 from the repository root. The recorded CPU analysis used Python 3.11.2, NumPy 2.4.6, Matplotlib 3.11.2, Pillow 13.0.0 and PyYAML 6.0.3. To regenerate the analysis tables and figures from existing exports, set up a CPU environment:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.4.6 matplotlib==3.11.2 Pillow==13.0.0 PyYAML==6.0.3
export PYTHONPATH="$PWD/code"
```

The material graph and enumeration run from this checkout without external data. For example, run `python -m planning.paper_reproduction --output /path/to/new/paper --figure`. Expect four loads and 36 distinct optimal partitions. Detector training and validation use the separate [CUDA setup](colab_baseline.md) and [detector requirements](../requirements.txt).

## Obtain the frozen inputs

| Input | Where to find it | Needed for |
|---|---|---|
| Official checkpoint and original test exports | [Team Drive experiment folder](https://drive.google.com/drive/folders/1tCrgmRkfuqu_Imz1VpS-z1uClRqSiVLJ), which contains `runs/` and `results/`. The [registry](../results/official_baseline/baseline_20261203_173607.json) records filenames and digests. | Reapply calibration to the original test exports |
| Parity result, released calibrators and held-out table | [phase3c_heldout_20261206T181143Z.zip](https://drive.google.com/file/d/1GpDCtLBnMCdyTIdqWqJEPVKnLeRDHoZ5/view), under `verified_release/` and `heldout/test_image_class.csv` | Reapply calibration or run planning directly from the released table |
| Frozen scenarios and original decisions | [phase4_5_planning_20261206T181143Z.zip](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view), under `planning/` and `design/` | Verify published planning outputs and compare fixed programs |
| Frozen 8,043-image training set | `laundry_symbols_clean_frozen.tar.gz` from the team’s CUDA handoff. The [manifest](../results/colab_data_package.json) records its size and checksum. | Retrain the detector |

A fresh Git clone contains the planners, frozen labels, audit metadata and configuration. For the final experiment, obtain the team handoffs from a project member with Drive access. The public [original dataset](../data/README.md) uses different split assignments. The two December 6 ZIPs contain source snapshots at `9271d89` and individual file checksums in `handoff_manifest.json`. Use the current branch for the subsequent fixed-program comparison.

For the full regression check, keep both ZIPs in a sibling directory called `../final_experiment`. From the repository root, extract these members alongside the ZIPs. The fixed-program test looks for this directory and skips its release check when the data are absent.

```sh
HANDOFF=../final_experiment
unzip -n "$HANDOFF/phase3c_heldout_20261206T181143Z.zip" 'heldout/*' 'verified_release/*' -d "$HANDOFF"
unzip -n "$HANDOFF/phase4_5_planning_20261206T181143Z.zip" 'planning/*' 'design/*' -d "$HANDOFF"
```

On merged main at `b4d6f16`, the [primary suite](../tests) passed all 87 tests with the release available, and the [supplementary suite](../experiments/washing_4label) passed all five. The supplementary Colab metrics remain the original authors’ recorded results.

## Run the analyses

From the repository root, set `BASELINE` to the official experiment directory above, `RELEASE` to the extracted Phase 3C `verified_release/` directory, and `OUT` to a fresh absolute path. Each command creates a subdirectory or adds reports to the one created by the preceding command.

```sh
export PYTHONPATH="$PWD/code"
python code/perception/heldout_calibration.py \
  --test-export "$BASELINE/results" \
  --checkpoint "$BASELINE/runs/laundry_yolov8n_clean_baseline/weights/best.pt" \
  --frozen-calibration "$RELEASE/frozen_calibration" \
  --parity-result "$RELEASE/parity/parity_result.json" --output "$OUT/heldout"
python -m planning.paper_reproduction --output "$OUT/paper" --figure
python -m planning.final_experiment --test-table "$OUT/heldout/test_image_class.csv" \
  --config results/final_design/planner_config.json --output "$OUT/planning"
python -m planning.report_final --test-table "$OUT/heldout/test_image_class.csv" \
  --output "$OUT/planning"
```

To reproduce planning from the released table alone, run the two planning commands above with both `--test-table` arguments pointing to the extracted `heldout/test_image_class.csv`. This path needs only the Phase 3C archive and the config in Git.

The validation-only settings were committed as `a0e4e8f` before scoring test baskets. The saved config SHA-256 is `348667d06a3c586ba713748d33a690d9a70bfdd10911a781fb743c6030493d12`. The preceding commit `5288ef0` freezes allocation, simulation and interval construction. To audit validation selection independently, run `python -m planning.garment_planner freeze` with `--validation-table` pointing to the original Phase 3A `diagnostics/validation_image_class.csv`, `--validation-oof` pointing to the Phase 3B `validation_calibrated_oof.csv`, and `--output` pointing to a new JSON file.

For presentation, use `heldout/figures/primary_reliability.pdf`, `paper/material_graph.pdf`, `planning/planning_table.pdf`, `planning/planning_comparison.pdf` and `planning/safety_efficiency.pdf`. The complete metric tables, support counts, source-cluster intervals and image-level calibrated output are in the Phase 3C archive. The Phase 4–5 archive contains panel assignments, basket decisions, seven-point sensitivity results, paired intervals, program use, worked examples and final findings.

## Fixed 30°C, no-bleach control

Put both original December 6 ZIPs in one directory, set `HANDOFF` to its absolute path, and extract the indicated inputs alongside the ZIPs. Use the current source checkout. The control verifies both ZIP hashes and reuses the released calibrated review assignments.

```sh
unzip -n "$HANDOFF/phase3c_heldout_20261206T181143Z.zip" 'heldout/*' -d "$HANDOFF"
unzip -n "$HANDOFF/phase4_5_planning_20261206T181143Z.zip" 'design/*' 'planning/*' -d "$HANDOFF"
python -m planning.fixed_program_ablation --release "$HANDOFF" --output "$OUT/ablation"
```

Use `comparison.csv` for outcomes, `program_use.csv` for loads and garment presentations by program, and `audit.json` for the fixed-versus-calibrated decision and partition checks. [Released control results](../results/posthoc_fixed_program/README.md) · [Control implementation](../code/planning/fixed_program_ablation.py)
