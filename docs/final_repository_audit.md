# Repository audit for team integration (historical snapshot)

> **Archive note:** This audit records GitHub state **before** PR #1 was merged. The primary YOLO / optimization branch has since been merged into `main` through [PR #1](https://github.com/mcong-h/Deep-Learning-and-AI-Project/pull/1) at merge commit `b4d6f165`. The branch/import instructions below are preserved for provenance, **not** current checkout instructions. For current code and reproducibility, start with the [root README](../README.md) and [reproduction guide](reproduce_final.md).

Checked December 7, 2026 (New York), before packaging the presentation update. The team remote is [mcong-h/Deep-Learning-and-AI-Project](https://github.com/mcong-h/Deep-Learning-and-AI-Project).

## What the team can clone

| Checked item | Result |
|---|---|
| Default branch on GitHub | `main` at `65ecb5300da2ed81e5c85b536c7224b7ff24c8f9` |
| Other advertised refs | One branch, `docs/research-plan-alignment` at `fde1f56`. The remote advertised zero tags and zero pull-request heads. |
| Local feature history at audit start | `codex/care-symbol-baseline` at `9271d893ca248fe47e899a7a4e8e95f9226bb3d4`. Nine commits ahead of team main, zero behind, with no upstream configured. |
| Availability of experimental work | Neither the design freeze `a0e4e8f` nor the final results commit `9271d89` was reachable from the advertised team branches. GitHub's commit API returned 422 for both and 200 for team main. The subsequent local presentation commit `bbe8879` added the research audit and fixed-program control, bringing the feature branch to ten commits ahead before this documentation update. |

The November 23 Colab bundle covers detector training. Use the final integration bundle or a published feature branch to obtain planning, calibration and presentation work.

## Files, dependencies and attribution

- The presentation tree at `bbe8879` has 181 files totalling 23,945,609 bytes. Its largest file is `results/evaluation_label_freeze.json` (3,162,706 bytes). The same upper bound holds for all blobs in the local object store and all history reachable from the valid branch refs. No raw image dataset, trained checkpoint or full training archive was tracked. The repository retains review contact sheets and the 2,700,143-byte frozen label archive with 8,043 text annotations.
- The ignore rules cover the original, converted and clean dataset directories, local duplicate clean directories, checkpoints, runs, caches, virtual environments and environment files. The audit added the exact name of the 1,054,048,213-byte frozen training archive, which can also be downloaded into a checkout. The checked-in label ZIP remains available to the verification code. [Ignore rules](../.gitignore) · [Frozen data manifest](../results/colab_data_package.json)
- The repository declares MIT for the authors' software and accompanying documentation. FormulaE's Laundry Symbols v1 is credited under CC BY 4.0. Dataset-derived labels and contact sheets retain that attribution. Modifications include polygon-to-box conversion, group-aware resplitting and one validation annotation correction from 40°C to 95°C. Ultralytics publishes separate licensing terms for its software and models. [Repository license](../LICENSE) · [Roboflow dataset](https://universe.roboflow.com/formulae/laundry-symbols-ivsbw-vnhn7/dataset/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Correction record](../results/evaluation_annotation_changes.json) · [Ultralytics terms](https://www.ultralytics.com/license)
- The detector requirements pin Ultralytics and PyYAML and allow a Pillow version range. The official registry records the CUDA export versions. The CPU reproduction guide pins the four analysis packages from the handoff manifest. The source and config alone reproduce the material graph. Replaying planning needs the archived held-out table. Reapplying calibration also needs the original test exports, release evidence and official checkpoint. The two December ZIPs passed all 87 and 82 manifest checks respectively. [Requirements](../requirements.txt) · [Registry](../results/official_baseline/baseline_20261203_173607.json) · [Reproduction steps](reproduce_final.md)

## Integrating the branch

This checkout has a malformed loose ref named `refs/heads/codex/care-symbol-baseline 2`. It contains the old team-main SHA. Whole-repository operations such as `git rev-list --all` and in-place `git bundle verify` can fail. The audit used explicit valid refs and verified a temporary branch bundle in a fresh clone. That clone reached `9271d89`, passed `git fsck --full` and reproduced the four-load, 36-partition material result.

1. Obtain the final integration bundle from the team handoff. Clone the team repository into a fresh directory and enter it. The clone supplies the team-main history required by an incremental bundle.
2. Set `BUNDLE` to its absolute path. Verify the advertised branch and import it. For the feature ref used in this audit:

   ```sh
   git bundle verify "$BUNDLE"
   git bundle list-heads "$BUNDLE"
   git fetch "$BUNDLE" refs/heads/codex/care-symbol-baseline:refs/heads/codex/care-symbol-baseline
   git switch codex/care-symbol-baseline
   git rev-parse HEAD
   git fetch origin
   git rev-list --left-right --count origin/main...HEAD
   git diff --stat origin/main...HEAD
   ```

3. Compare the imported tip with the final handoff manifest. Review any newer commits on main. Run the [reproduction checks](reproduce_final.md) with the appropriate data handoffs. A team member with publishing access can push the feature branch with `git push -u origin codex/care-symbol-baseline` and open a pull request into `main`. After review and merge, fetch the remote again and confirm the approved changes on `origin/main`.
