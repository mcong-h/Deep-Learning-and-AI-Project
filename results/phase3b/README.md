# Phase 3B calibration handoff

The [validation findings](calibration_findings.md) report out-of-fold image-level symbol presence for the official experiment `baseline_20261203_173607`. The [prespecified comparison](../../docs/calibration_methods.md) describes how the candidates were fit and selected. The class summary includes all eligible methods and the support file covers all 49 classes.

The local fit has status `cpu_conditional`. Open the [CUDA parity notebook](../../notebooks/calibration_parity_colab.ipynb) with a Colab GPU and mount the university Drive. The notebook reads the timestamped handoff from the [experiment calibration folder](https://drive.google.com/drive/folders/1eKW_tjaQa9N_zlu7j9rX4NyiVEQa708W) and performs the [32-image parity check](../../docs/calibration_parity.md). It writes the decision, frozen fit, report and checksums to a new Drive directory. A failed parity check triggers a complete validation re-export with the official CUDA configuration before fitting.

The handoff archive includes the fitted parameters, input and implementation hashes, all out-of-fold predictions, per-fold scores, group-bootstrap intervals, reliability bins, precision–recall points and figures. The separate validation ZIP at the experiment root contains the input scores and the original four group folds. For a local CPU reproduction, extract the validation ZIP into `$VALIDATION` and run these commands from the repository root with a fresh output path.

```sh
python code/perception/calibration_fit.py --diagnostics "$VALIDATION/diagnostics" --output "$OUTPUT"
python code/perception/calibration_report.py --analysis-dir "$OUTPUT"
```

The [held-out application script](../../code/perception/calibration_apply.py) is reserved for the next phase and requires a parity-cleared bundle.
