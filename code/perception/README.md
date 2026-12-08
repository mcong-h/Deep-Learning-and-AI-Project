# Perception Module

This module will convert garment and care-label images into structured garment profiles.

Planned responsibilities:
- garment photo → color and garment-type predictions;
- care-label photo → material composition and wash/care constraints;
- expose confidence values or probability distributions;
- return a shared `GarmentProfile` defined in `code/schema.py`.

The first implementation should favor information explicitly available on the care label over guessing exact material composition from garment appearance alone.

## Current detector-only implementation (2026-11-23)

The implementation scope is now **care-symbol object detection only**. Material and color are known/manual metadata; the earlier planned classifiers/OCR above are not part of this baseline. See [baseline commands and output contracts](../../docs/perception_baseline.md) and [dataset instructions](../../data/README.md). Existing project documentation is preserved for context.

For the current frozen-label experiment, use [the CUDA/Colab guide](../../docs/colab_baseline.md). `run_frozen_test.py --stage evaluate --device 0 --batch 1` performs the single test evaluation; `--stage export` subsequently produces confidence/error-analysis outputs without repeating evaluation. Training remains batch 16 and all 49 classes. `frozen_labels.py` verifies an extracted transfer against the saved label/image hashes.
