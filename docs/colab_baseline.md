# Frozen 49-class YOLOv8n baseline in Google Colab

This workflow uses the adjudicated, frozen clean split. It never rebuilds splits or reapplies correction recommendations. Training happens only in your CUDA runtime. The local MPS attempt stopped after two batches, with no completed epoch and no held-out evaluation.

## Files to bring

Upload these two supplied handoff files to Colab's `/content` directory using the Files panel (or copy them from your mounted Google Drive):

- `care-symbol-baseline.bundle`: the complete committed repository branch, including all scripts and audit/freeze artifacts.
- `laundry_symbols_clean_frozen.tar.gz`: the exact prepared dataset, about 1.1 GB. Extracts to `data/laundry_symbols_clean/` inside the repository.

The repository checkout must contain `requirements.txt`, `code/perception/`, and `results/`. The essential results files are `evaluation_label_freeze.json`, `clean_split_manifest.csv`, `clean_class_counts.csv`, `wash_subset_counts.csv`, `colab_data_package.sha256`, and the adjudication evidence. Keep all of `results/` to preserve provenance and the historical original-split ground-truth reference. `tests/` supports optional software verification; `docs/` explains the protocol.

The dataset contains `data.yaml`, `train/images/`, `train/labels/`, `valid/images/`, `valid/labels/`, `test/images/`, and `test/labels/`, with original-split subdirectories inside each images/labels directory. Preserve those subdirectories. It has 5,626/1,608/809 train/validation/test images and 34,806/10,314/5,185 objects. One validation 40C→95C correction is already applied; test labels are unchanged. All 1,349 polygons are already converted to boxes.

You do not need the original Roboflow download, the earlier detection-only dataset, the `laundry_symbols_clean 2` local duplicate folder, the local virtual environments, local MPS run, or any local checkpoint. Dataset images and checkpoints remain outside Git.

## 1. Select a GPU and obtain the exact committed branch

In Colab select **Runtime → Change runtime type → GPU** before setup. A GPU allocation is subject to availability; the check below intentionally fails if CUDA is unavailable. [Colab FAQ](https://research.google.com/colaboratory/faq.html).

Run this Colab cell after both handoff files are in `/content`:

```python
!git clone https://github.com/mcong-h/Deep-Learning-and-AI-Project.git /content/Deep-Learning-and-AI-Project
%cd /content/Deep-Learning-and-AI-Project
!git fetch /content/care-symbol-baseline.bundle codex/care-symbol-baseline
!git checkout -B codex/care-symbol-baseline FETCH_HEAD
!git log -1 --oneline
```

The bundle fetch is required: this handoff was committed locally and was not pushed to GitHub. A plain GitHub clone alone does not contain the new work. Alternatively, the bundle is a self-contained repository and can be cloned directly instead of the entire cell above:

```python
!git clone --branch codex/care-symbol-baseline /content/care-symbol-baseline.bundle /content/Deep-Learning-and-AI-Project
%cd /content/Deep-Learning-and-AI-Project
!git remote set-url origin https://github.com/mcong-h/Deep-Learning-and-AI-Project.git
```

Run only one clone method in a fresh `/content/Deep-Learning-and-AI-Project` directory.

## 2. Install dependencies and check CUDA

```python
%pip install -r requirements.txt
import torch, ultralytics
assert torch.cuda.is_available(), 'Select a GPU runtime before proceeding; do not fall back to CPU or MPS.'
print('GPU:', torch.cuda.get_device_name(0))
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('Ultralytics:', ultralytics.__version__)
assert ultralytics.__version__ == '8.4.216'
!nvidia-smi
```

Use Colab's CUDA-enabled PyTorch installation. `requirements.txt` pins Ultralytics/PyYAML and permits compatible Pillow; it does not install Mac-specific wheels. Do **not** install `results/baseline_environment_requirements.txt`, which records the historical Mac environment. [Ultralytics installation guide](https://docs.ultralytics.com/quickstart/).

## 3. Persist results and checkpoints in Drive

Recommended before training because Colab VM storage is temporary. Mount Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then run this **once**, in a Bash cell. The existence check prevents overwriting a previous experiment or losing its evaluation-attempt ledger:

```bash
%%bash
set -euo pipefail
cd /content/Deep-Learning-and-AI-Project
EXPERIMENT_DIR=/content/drive/MyDrive/laundry_baseline_frozen_01
test ! -e "$EXPERIMENT_DIR"
mkdir -p "$EXPERIMENT_DIR/runs"
mv results "$EXPERIMENT_DIR/results"
ln -s "$EXPERIMENT_DIR/results" results
ln -s "$EXPERIMENT_DIR/runs" runs
python -m pip freeze > "$EXPERIMENT_DIR/colab_environment_requirements.txt"
nvidia-smi > "$EXPERIMENT_DIR/nvidia-smi.txt"
git rev-parse HEAD > "$EXPERIMENT_DIR/repository_commit.txt"
```

If reattaching after a runtime reset, clone/install/extract again, then replace the freshly cloned `results/` with a link to the **existing** experiment's results and link its `runs/`. Do not overwrite those persisted directories or delete the held-out ledger. The training launcher refuses a populated run directory; this handoff does not silently restart or resume a partially completed run.

## 4. Extract and verify the existing clean split

Run the following Bash cell. This is transport verification against existing hashes, not another broad annotation/leakage audit or split optimization.

```bash
%%bash
set -euo pipefail
cd /content
sha256sum -c Deep-Learning-and-AI-Project/results/colab_data_package.sha256
cd /content/Deep-Learning-and-AI-Project
test ! -e data/laundry_symbols_clean
tar -xzf /content/laundry_symbols_clean_frozen.tar.gz -C .
python code/perception/frozen_labels.py \
  --data-root data/laundry_symbols_clean \
  --freeze results/evaluation_label_freeze.json \
  --manifest results/clean_split_manifest.csv
```

Expected: `Frozen dataset verified: 8043 labels; image hashes checked: True`. The portable `data.yaml` uses relative paths. Do not run `build_clean_split.py`, `prepare_detection_dataset.py`, `adjudicate_evaluation.py`, or `refresh_review_grids.py` as part of this baseline handoff.

Optional software checks (no training or inference):

```python
!python -m unittest discover -s tests -v
```

## 5. Train once: CUDA 0, 30 epochs, batch 16, 640 pixels, seed 42

```bash
%%bash
set -euo pipefail
cd /content/Deep-Learning-and-AI-Project
mkdir -p runs/laundry_yolov8n_clean_baseline
python -u code/perception/train_detector.py \
  --data data/laundry_symbols_clean/data.yaml \
  --frozen-labels results/evaluation_label_freeze.json \
  --epochs 30 --batch 16 --imgsz 640 --seed 42 \
  --device 0 --workers 2 --patience 0 \
  --output-dir runs/laundry_yolov8n_clean_baseline \
  2>&1 | tee runs/laundry_yolov8n_clean_baseline/console.log
```

The existing launcher downloads pretrained `yolov8n.pt` and fine-tunes all 49 classes. `--patience 0` disables early stopping so the requested 30 epochs run. Unchanged baseline settings: AdamW, lr0=0.001, weight_decay=0.0005, deterministic mode, mild translate=0.05 and scale=0.1; no flips, rotations, mosaic, mixup or HSV augmentation. Best checkpoint selection uses validation mAP@50:95. Test data is not used during training.

Preserved in `runs/laundry_yolov8n_clean_baseline/`: `weights/best.pt`, `weights/last.pt`, `results.csv`, `results.png`, Ultralytics plots, `args.yaml`, `requested_training_config.json`, `run_metadata.json`, `training_progress.json`, the frozen-label verification record and console log. These run/checkpoint files are gitignored. The default pretrained model download is also ignored.

## 6. Evaluate the best checkpoint exactly once

After training succeeds, run:

```python
!python -u code/perception/run_frozen_test.py --stage evaluate --device 0 --batch 1
```

Creates `results/detection_metrics.json` and `results/per_class_metrics.csv` plus Ultralytics test plots in `results/test_evaluation/`. The wrapper verifies that 30 epochs completed, checks frozen labels, selects `weights/best.pt`, and creates an exclusive `results/heldout_evaluation_attempt.json`. A second evaluation invocation is rejected. The detailed log is `runs/laundry_yolov8n_clean_baseline/heldout_evaluation.log`.

Inference batch 1 is deliberate and independent of training batch 16: it limits timed NMS work without changing the model or thresholds. Fixed settings: conf=0.001, NMS IoU=0.7, max_det=1000, imgsz=640, seed=42, FP32, CUDA device 0. Precision/recall are Ultralytics' reported values at its selected F1 point; AP integrates over retained confidences. No operating threshold is selected for downstream use using test outcomes.

For transparency, the wrapper invokes `evaluate_detector.py` with those settings. Use the wrapper command above rather than separately rerunning the underlying evaluator.

## 7. Export predictions, confidence scores and error analysis

Run after the evaluation command succeeds:

```python
!python -u code/perception/run_frozen_test.py --stage export --device 0 --batch 1
```

This runs the existing `predict_detector.py` pipeline and `summarize_baseline.py`; it does not recompute or replace held-out AP metrics. The wrapper verifies the checkpoint/freeze hashes match the evaluation, preserves the old original-split GT files under `results/original_split_reference/`, and creates:

- `results/test_predictions.csv`
- `results/test_ground_truth.csv` — now the frozen clean held-out set: 809 images, 5,185 objects
- `results/test_symbol_scores.csv` — 809 rows, one `image_id` plus 49 class scores
- `results/test_detection_matches.csv`, `test_image_manifest.csv`, `prediction_metadata.json`
- `results/error_analysis.json`, `baseline_error_counts.csv`, `baseline_analysis_summary.json`
- `results/high_confidence_false_positives.csv`, `low_confidence_true_positives.csv`, `missed_symbols.csv`
- `results/downstream_class_metrics.csv`, `confidence_histogram.csv`
- `results/figures/detection_examples/` and `results/figures/baseline/confidence_distributions.png`

Matching is confidence-ordered, greedy, same class and IoU≥0.5. High-confidence FP means score≥0.8; low-confidence TP means score≤0.3. These are fixed diagnostic cutoffs. Each image/class score is the maximum retained post-NMS confidence, or zero if no detection is retained. Scores are uncalibrated; raw logits are not invented. No calibration or planner is implemented.

The export log is `runs/laundry_yolov8n_clean_baseline/prediction_export.log`. Main downstream candidates remain 30C, 40C and DN_bleach, conditional on label credibility; the other wash classes, including rare safety-critical ones, remain exploratory. Do not alter frozen test labels after viewing errors. Any suspected new annotation problem belongs in a separate post-hoc record.

The two stage commands can instead be replaced by **one** command `python code/perception/run_frozen_test.py --stage all --device 0 --batch 1`. Do not run both alternatives.

## 8. Check completion and retain the artifacts

```python
import json
from pathlib import Path
progress=json.loads(Path('runs/laundry_yolov8n_clean_baseline/training_progress.json').read_text())
ledger=json.loads(Path('results/heldout_evaluation_attempt.json').read_text())
assert progress['complete'] and progress['completed_epochs']==30
assert ledger['status']=='evaluation_and_export_complete' and ledger['frozen_labels_unchanged']
metrics=json.loads(Path('results/detection_metrics.json').read_text())
print({k:metrics[k] for k in ['map50','map50_95','precision','recall']})
print('Best epoch:',progress['best_epoch'])
```

With the Drive links above, all results, checkpoints and logs are already persisted under `MyDrive/laundry_baseline_frozen_01/`. Keep the exact Git bundle, dataset archive/checksum and environment records alongside them. The original local adjudication and frozen-label hash are unchanged by this CUDA handoff.

A failed or interrupted evaluation/export is retained in the ledger and requires explicit recovery; do not delete the ledger or blindly rerun test evaluation.
