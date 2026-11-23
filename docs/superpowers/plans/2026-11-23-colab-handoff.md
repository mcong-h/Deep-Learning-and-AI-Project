# CUDA/Colab handoff

User-approved scope: preserve current frozen-label work, commit current changes on codex/care-symbol-baseline, prepare exact Colab commands. Never restart local training.

- [x] Make the held-out wrapper accept CUDA device 0 and separate evaluate/export stages while preserving its single-attempt ledger.
- [x] Add a lightweight transfer verification CLI using existing frozen hashes and split manifest; no split rebuilding or broad audit.
- [x] Package the existing prepared dataset outside Git; include only images, label files and the unchanged portable YAML.
- [x] Write a Colab guide with dependency installation, dataset extraction, frozen-hash verification, exact training/evaluation/export commands and persistent artifact backup.
- [x] Run focused tests and verify frozen artifacts, staged file sizes and checkpoint/data exclusions.
- [x] Commit on the existing branch and provide a Git bundle for Colab access without an unrequested push.

Verification: 14 tests passed; all 16,087 archive entries matched frozen image/label/YAML hashes. Static CUDA workflow review found no serious issues. Commit and bundle creation are the final handoff operations. No local training or inference was run.
