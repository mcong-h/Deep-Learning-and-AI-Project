# Validation CPU–CUDA parity protocol

The official held-out export used CUDA device 0. The archived validation export used an Apple arm64 CPU. Both use the same checkpoint SHA-256 `d380d73cd260b399ebe0698102a22cda8fa9170f2ece2b248009aec30ef6e3e9` and the frozen labels. The comparison uses only the validation split. The official test metadata and exporter source identify the target configuration.

| Component | Saved CPU validation | Official CUDA target |
|---|---|---|
| Python / platform | 3.11.2, macOS 15.6.1 arm64 | 3.13.16, Linux x86_64 |
| Ultralytics | 8.4.216 | 8.4.216 |
| PyTorch | 2.15.0 | 2.14.1+cu130 |
| Torchvision | 0.29.2 | 0.29.1+cu130 |
| NumPy / PyYAML | 2.4.6 / 6.0.3 | 2.4.6 / 6.0.3 |
| Pillow | 13.0.0 | 11.3.0 |

Both prediction calls request image size 640, single-image lists, batch size 1, seed 42, FP32 (legacy `half=False`, equivalent to `quantize=None` in 8.4.216), no test-time augmentation, and stride-aware rectangular letterboxing. The pinned package EXIF-transposes Pillow inputs, resizes and pads, converts channels to RGB, transposes to BCHW and divides by 255. The checkpoint selects the best class per candidate. The exporter loads Torchvision before inference and uses class-aware NMS, confidence floor 0.001, IoU 0.7 and at most 1,000 detections per image. The confidence for each image and class is its maximum retained score with zero as the proxy for an empty detection set. Coordinates are normalized xywh in the original image frame. Object matching at IoU 0.5 and visualization cutoffs of 0.8/0.3 follow inference. The CPU run saved zero example images per category and the official run saved three. The official environment lists overlapping OpenCV wheels, so the shared-object build used in that historical run is unresolved. The new run records the imported OpenCV version, GPU, CUDA/cuDNN, precision policy and predictor arguments. FP32 configuration alone does not establish numerical equality.

## Sample and decision fixed before CUDA inference

The frozen proposal has four folds and 82 allocation groups. In each fold, sort group IDs by SHA-256 of the UTF-8 string `phase3b-parity-v1|<group ID>` and take the first eight. For each group, take the validation image minimizing the same salted hash of its manifest `clean_image_path`. This uses group IDs, fold assignments and image paths. The sample spans 32 distinct groups and 32 images, with 1,568 image-class pairs and 2,516 CPU boxes. The sampled manifest SHA-256 is `1e6653e612643c067740b16b21fd03a1cbda12f161a0b0a5dbe7b9b97b045295`. Each sample image is checked against the original split manifest. The 32-image sample is a technical screen with limited sensitivity to rare discrepancies.

Pair boxes within each image and class by greatest IoU at or above 0.90, assigning each box once. Equal overlaps use the CPU/CUDA input indices in ascending order. Preserve unmatched detections on either side. For every image and class record both maximum scores, both detection counts and the presence flip. For each paired box record confidence difference, maximum normalized coordinate difference and IoU. The following engineering tolerances apply jointly. Exceeding any one requires a fresh complete CUDA validation export before the final fit.

| Measured discrepancy | Maximum accepted |
|---|---:|
| Maximum absolute difference in any image-class score | 0.020 |
| Largest classwise mean absolute score difference across all 32 images | 0.005 |
| Detection-availability flips across 30C, 40C, DN_bleach, DN_wash and hand_wash | 0 |
| Fraction of all image-class pairs with a detection-availability flip | 1% |
| Number of unmatched boxes divided by the sum of CPU and CUDA box counts | 2% |
| Unmatched boxes at confidence ≥0.25 | 0 |
| Maximum absolute confidence difference on matched boxes | 0.020 |

These cutoffs prioritize input changes that directly affect the calibrator, including any movement between detected and missing branches in the five evaluated classes, while allowing occasional low-score NMS differences. A passing screen permits fitting on the archived CPU validation data. A material change routes fitting to the newly exported CUDA data, preserving the CPU source and prior fits. A runtime, version, provenance or incomplete-NMS failure leaves parity unresolved.

## Colab execution and provenance

Open `notebooks/calibration_parity_colab.ipynb` on a Colab GPU and run all cells. It verifies the original validation ZIP on Drive, the official checkpoint, the predeclared sample and its CPU detections. Logs and comparison tables are written directly into a separate timestamped Drive folder under `Laundry_Project/experiments/baseline_20261203_173607/calibration/`. If a full re-export is required, the notebook assembles the three validation archive parts, checks its SHA-256 and all validation image/label hashes, and runs the existing export and diagnostic scripts there. It retains the original fold assignment, reruns OOF assessment and reporting, and saves fitted parameters with the parity-decision digest. Application to held-out observations is a subsequent phase.

### Repeating the December 4 run

The Tesla T4 run `cuda_validation_20261204T045856Z_bf9ef791` produced two comparison tables and stopped before recording runtime precision or a decision. In 8.4.216 the configuration migrates the legacy flag to `quantize` and removes `half`. The corrected code selects the argument supported by the installed schema and records it alongside the resolved configuration, the backend FP16 flag, the CUDA device, native forward input and parameter dtypes/devices, and CUDA autocast state. Every sample image must have an observed forward pass. The gate requires FP32 tensors and parameters on CUDA:0 with autocast off.

The corrected Colab notebook pins the repaired archive by name and SHA-256. Cell 1 opens a new output directory and looks for the previous runtime's pinned interpreter. With that runtime active, copy cells 1 and 3 into the running notebook. Run cell 2 only if cell 1 requests environment setup. Cell 3 releases the archived CPU fit on a pass by verifying the original model bundle digest and recording parity evidence alongside the same coefficients. Run cell 4 only when cell 3 reports a material difference. It regenerates validation predictions, then fits and reports using the original group folds. All run outputs go directly to the university Drive.

To reconstruct the small transport sample, run the following command from the repository root. The output directory must be new.

```sh
python code/perception/calibration_parity.py prepare \
  --cpu-root ../baseline_20261203_173607_validation \
  --data-root ../../work/official_validation_data \
  --output ../parity_rebuilt
```
