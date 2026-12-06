# Reproduce the frozen final experiment

The held-out and planning backup archives each contain a source snapshot under `repo/`. The Phase 3C archive includes the successful Drive parity run under `verified_release/`. The planning archive includes the frozen config and exact scenario and model decisions. For setup, use Python 3.11+ and install the scientific packages in `requirements.txt`, or reuse the baseline environment. Local analysis used Python 3.11 and NumPy; package versions and commit identities are in the handoff metadata. The read-only experiment directory on Drive contains the official trained checkpoint and the original test exports. These commands take a new, empty output destination. A CPU is sufficient.

From the extracted source snapshot, set `BASELINE` to the experiment directory containing `runs/` and `results/`, and `RELEASE` to the verified December 6 run directory containing `parity/` and `frozen_calibration/`. Set `OUT` to a fresh absolute path.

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

The validation-only settings were committed as `a0e4e8f` before scoring test baskets. The saved config SHA-256 is `348667d06a3c586ba713748d33a690d9a70bfdd10911a781fb743c6030493d12`. The preceding commit `5288ef0` freezes allocation, simulation and interval construction. To audit validation selection independently, run `python -m planning.garment_planner freeze` with `--validation-table` pointing to the original Phase 3A `diagnostics/validation_image_class.csv`, `--validation-oof` pointing to the Phase 3B `validation_calibrated_oof.csv`, and `--output` pointing to a new JSON file.

For presentation, use `heldout/figures/primary_reliability.pdf`, `paper/material_graph.pdf`, `planning/planning_table.pdf`, `planning/planning_comparison.pdf` and `planning/safety_efficiency.pdf`. The complete metric tables, support counts, source-cluster intervals and image-level calibrated output are in the Phase 3C archive. The Phase 4–5 archive contains panel assignments, basket decisions, seven-point sensitivity results, paired intervals, program use, worked examples and final findings.
