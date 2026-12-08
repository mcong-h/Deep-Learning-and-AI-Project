# Colab handoff: four-label ResNet18 to laundry decisions

This is a **reconstructed, documented workflow** based on the team's completed December 7 Colab experiment. It is meant to let another teammate understand or rerun the approach. The committed Python files are an organized implementation, not a byte-for-byte export of every historical notebook cell; exact output may differ by environment, data version and random seed.

## A. Inputs and scope

- Source: a local or Google Drive folder named `laundry_symbols_clean`, with `data.yaml`, `train/images/**`, `train/labels/**`, `valid/images/**`, `valid/labels/**`, `test/images/**`, `test/labels/**`.
- **Important:** original labels were nested further than a normal YOLO example, e.g. `train/images/train/sample.jpg` and `train/labels/train/sample.txt`. `Path.rglob` and *relative paths* are required.
- Target image-level labels are `30C`, `40C`, `hand_wash`, `DN_wash`. They are **multi-label**, not four mutually exclusive categories.
- Observed valid counts: 5,626 train / 1,608 validation / 809 test; 20 train files missing annotations were skipped.
- Do not train using data-labeled `out_of_scope` as if it were proof that other washing requirements are absent. The four-label setup is limited to the selected symbols.

## B. Colab startup

1. Open a new Colab notebook (or an existing one with a fresh runtime).
2. Runtime → Change runtime type → **T4 GPU** when available.
3. Mount Drive with:

```python
from google.colab import drive
drive.mount('/content/drive')
```

4. Obtain the repository in Colab: `!git clone https://github.com/mcong-h/Deep-Learning-and-AI-Project.git`; then use `%cd /content/Deep-Learning-and-AI-Project/experiments/washing_4label`.
5. Install dependencies: `!pip install -r requirements.txt` (Colab generally includes a CUDA-compatible PyTorch).
6. Verify `import torch; print(torch.cuda.is_available())`. GPU availability affects speed, not which labels exist.

**Colab runtime changes clear local `/content` files.** Dataset and checkpoints in Google Drive persist. Mount Drive again and regenerate any temporary CSV/checkpoint that was not backed up.

## C. Convert YOLO annotations to image-level CSV

With the dataset already unpacked in Drive:

```bash
python prepare_yolo_csv.py \
  --dataset "/content/drive/MyDrive/data 2/laundry_symbols_clean" \
  --out data/processed
```

This creates `train_split.csv`, `val_split.csv`, `test_split.csv` with columns

```text
image_path,30C,40C,hand_wash,DN_wash,out_of_scope
```

The conversion skips images with missing or malformed annotations and prints their counts. Check that every `image_path` exists. If using the exact older Colab results, note that the original dataset was later recognized as FormulaE Laundry Symbols; preserve the correct dataset attribution and license in shared materials.

For speed, optionally copy the dataset from Drive to `/content/laundry_symbols_clean` and replace the *prefix only* in CSV paths, validating path existence before training. Otherwise train directly from Drive (slower).

## D. Train ResNet18

```bash
python train.py --data-dir data/processed --epochs 12 --batch-size 16 \
  --patience 4 --output results/new_dataset
```

- 224×224 RGB inputs; pretrained ResNet18; four sigmoid outputs.
- Weighted BCE; train final layers; mild augmentation; early stopping on validation micro-F1.
- The run reported **best validation micro-F1 0.4948 at epoch 6**, stopped at epoch 10, final weighted training loss **0.0874**.
- `results/new_dataset/washing_model.pt` is a binary checkpoint, intentionally not committed to GitHub. Back it up to Drive.
- A lower train BCE on later epochs does not mean a later checkpoint is better.

## E. Fit calibration (validation only)

```bash
python calibrate.py --checkpoint results/new_dataset/washing_model.pt \
  --val-csv data/processed/val_split.csv \
  --output results/new_dataset/temperature.json
```

Measured in the Colab run: temperature **3.5361**, validation BCE **0.8285 → 0.5406**.

## F. Evaluate and tune class thresholds

```bash
python evaluate_thresholds.py \
  --checkpoint results/new_dataset/washing_model.pt \
  --val-csv data/processed/val_split.csv \
  --test-csv data/processed/test_split.csv \
  --temperature results/new_dataset/temperature.json \
  --out results/new_dataset/threshold_evaluation.json
```

On the original Colab experiment, test raw binary ECE was **0.2092**, calibrated ECE **0.1778**. The recorded per-label scores are in [results](../../docs/washing_four_label_experiment_results.md). F1 and ECE quantify **different** properties; better ECE need not improve F1 or planning.

The reported test split was examined repeatedly during development and must **not** be presented as a pristine independent holdout.

## G. Export four scores per image

```bash
python predict.py --test-csv data/processed/test_split.csv \
  --checkpoint results/new_dataset/washing_model.pt \
  --temperature results/new_dataset/temperature.json \
  --predictions results/new_dataset/planning_predictions.csv
```

Prediction contract:

```text
image_path,30C,40C,hand_wash,DN_wash,...,
raw_30C,raw_40C,raw_hand_wash,raw_DN_wash,
cal_30C,cal_40C,cal_hand_wash,cal_DN_wash
```

The four sigmoid scores do not need to sum to 1.

## H. Run the simplified four-label planner

```bash
python run_planner.py \
  --predictions results/new_dataset/planning_predictions.csv \
  --thresholds results/new_dataset/thresholds.json \
  --capacity 4 --risk-limit 0.20 --evidence-limit 0.50 \
  --output results/new_dataset/planner_results
```

The planner compares oracle, top-label deterministic, raw-score risk screening and calibrated-score screening. Outputs include `planning_comparison.csv`, `decisions_*.csv` and `loads_*.json`. Each image acts as **one hypothetical garment**, not a validated household item.

The eligibility rule sends suspected `hand_wash`/`DN_wash` images and poorly supported machine-wash symbols to review. Its `risk-limit` is a heuristic limit on scores, **not** a true probability of damage.

The simplified 30°C/40°C temperature requirements do not produce substantive conflict edges among eligible candidates. With 120 accepted images and capacity 4, 30 loads are produced. This is **capacity-limited grouping**, not empirical evidence of gains from complex graph coloring.

## I. Risk-threshold sensitivity (validation first)

Export validation predictions using the same `predict.py` but with `val_split.csv` and a fresh destination, then run `run_planner.py` with the validation predictions at several risk limits while keeping `evidence-limit=0.50` fixed. **Do not choose a new threshold by repeatedly peeking at the test set.**

Observed calibrated **validation** outcomes (1,608 images):

| risk limit | accepted | false-accept rate among accepted |
| --- | ---: | ---: |
| 0.05 | 15 | 0.0% |
| 0.10 | 92 | 7.6% |
| 0.15 | 221 | 8.1% |
| 0.20 | 370 | 7.8% |

Observed **test** outcomes (809 images), exploratory:

| risk limit | accepted | false accepts | false-accept rate among accepted |
| --- | ---: | ---: | ---: |
| 0.10 | 21 | 8 | 38.1% |
| 0.20 | 120 | 37 | 30.8% |

The validation/test disagreement is material. Treat results as limitations of the screening design and/or data, not a deployed safety certification.

## J. Save and hand off

- Keep dataset folders, CSVs and `*.pt` out of GitHub; save them in team Drive if you have permission.
- Commit small source files, documentation, config, tests and **aggregated metrics**.
- Tests: `python -m unittest discover -s . -p 'test_*.py'`.
- Handoff to YOLO teammate: [INTEGRATION_HANDOFF.md](INTEGRATION_HANDOFF.md).
