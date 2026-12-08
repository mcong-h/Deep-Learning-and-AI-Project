# Final Research Figures

This folder is reserved for the **five original, verified experimental figures** used to communicate the team's YOLO-primary / optimization results.

**Status:** Figure binaries have **not yet been added**. The source archives below are external team handoffs; the current repository does not contain their original image bytes. Do not mistake this manifest for completed figure upload. Do not substitute newly reconstructed or illustrative figures for the frozen experiment outputs.

| Expected file | Purpose | Priority | Exact archive member |
| --- | --- | --- | --- |
| `material_graph.png` | Eight-material graph, 12 conflicts, and a four-load optimal coloring from the Geng et al. reproduction | Core | `paper/material_graph.png` |
| `primary_reliability.png` | Calibration reliability of image-level care-label presence scores | Core | `heldout/figures/primary_reliability.png` |
| `planning_table.png` | Six planning strategies at the validation-selected risk tolerance | Core | `planning/planning_table.png` |
| `planning_comparison.png` | Strategy comparisons with panel-resampled uncertainty | Recommended | `planning/planning_comparison.png` |
| `safety_efficiency.png` | Planning sensitivity across prespecified risk tolerances | Core | `planning/safety_efficiency.png` |

## Original source releases

- **Planning figures** (all except reliability): [team phase-4/5 planning handoff ZIP](https://drive.google.com/file/d/1HE1CdLk7Iup7wJBnuAKurJzcTyhkW8aq/view), named `phase4_5_planning_20261206T181143Z.zip`.
- **Reliability figure:** [team phase-3c held-out handoff ZIP](https://drive.google.com/file/d/1GpDCtLBnMCdyTIdqWqJEPVKnLeRDHoZ5/view), named `phase3c_heldout_20261206T181143Z.zip`.

These are the research team's source links already documented in [the reproduction guide](../../../docs/reproduce_final.md); access depends on the team's Drive sharing settings. A Google Drive link is not the same as a file committed to GitHub. Preserve the originals and any source-provided checksums.

## Add the originals

After **downloading the two ZIPs** from the team Drive, run from the repository root:

```bash
python scripts/import_final_figures.py \
  --planning-zip "/path/to/phase4_5_planning_20261206T181143Z.zip" \
  --heldout-zip "/path/to/phase3c_heldout_20261206T181143Z.zip"
```

This script reads the specified source members, copies their original bytes to this directory, checks PNG signatures, records SHA-256 hashes and **refuses to silently overwrite existing figures**. It does not redraw plots or change research outputs.

Inspect the extracted figures and confirm they match the final experiment's captions. Commit the five PNGs and generated `figure_sources.json` in a separate, reviewable commit. If original PDFs are also available, they can be added separately, but **PDF copies are optional** for the GitHub figure collection and should not be recreated without verifying consistency.

## Appropriate claims

These figures come from the primary YOLO + constrained planning study, not the independent ResNet18 experiment. The main comparison uses 216 simulated baskets and 2,427 image-based garment presentations. Reported violations measure annotation-rule disagreement, not measured garment damage. At the chosen risk tolerance, the fixed 30°C/no-bleach control replicated the calibrated policy's outputs, limiting any causal claim that calibration itself improved safety.

See [final results](../../../docs/final_results.md), [research audit](../../../docs/final_research_audit.md) and [fixed-program ablation](../../posthoc_fixed_program/README.md).
