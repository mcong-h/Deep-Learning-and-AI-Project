# Laundry Symbols v1

Source: [Roboflow Laundry Symbols v1, workspace `formulae`](https://universe.roboflow.com/formulae/laundry-symbols-ivsbw-vnhn7/dataset/1).
The downloaded metadata identifies the dataset license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the dataset to its Roboflow contributors and retain the source URL, version, and modification notice when sharing derived annotations. The repository's code license does not replace the dataset license.

The export contains **8,043 images and 49 classes**: 5,645 train, 1,587 validation, and 811 test. The metadata describes YOLOv8 annotations, 640×640 stretched resizing, grayscale preprocessing, and no augmentation during this export. Some supplied images already look rotated, reflected, or noise-corrupted; “no augmentation” is an export-metadata statement, not proof that upstream images are unmodified or independent.

The raw annotations contain both five-field detection boxes and polygon rows. Our reproducible preparation converts each valid polygon to its axis-aligned enclosing box, without changing class IDs, image membership, or original files. This is an explicit annotation-format conversion, not a model prediction. See `results/dataset_audit_original/`, `results/dataset_audit/`, and `results/data_preparation/` for the recorded audit and conversion details.

Obtain version 1 from the source link, choose **Download Dataset → YOLOv8**, and extract it locally. Keep any downloaded API credentials out of Git. For Colab/Kaggle, upload or mount the downloaded archive and extract it in an accessible directory. No Roboflow API library is needed by this implementation.

Expected raw structure:

```text
data/laundry_symbols_yolov8/
  data.yaml
  README.dataset.txt
  README.roboflow.txt
  train/{images,labels}/
  valid/{images,labels}/
  test/{images,labels}/
```

The directory may live outside the repository: pass its `data.yaml` via `--data`. Paths are resolved relative to the YAML (or `--data-root`), with a documented fallback for this export's incorrect leading `../`. The source YAML is never rewritten.

From the repository root:

```bash
python -m pip install -r requirements.txt
python code/perception/inspect_dataset.py \
  --data data/laundry_symbols_yolov8/data.yaml \
  --output-dir results/dataset_audit_original
# The unprepared export exits nonzero because polygon rows are not detection boxes.
python code/perception/prepare_detection_dataset.py \
  --data data/laundry_symbols_yolov8/data.yaml \
  --output-dir data/laundry_symbols_detection
python code/perception/inspect_dataset.py \
  --data data/laundry_symbols_detection/data.yaml \
  --output-dir results/dataset_audit
```

Preparation refuses an existing destination. It validates labels before writing, uses hardlinks for images when supported (copies otherwise), and writes new labels plus a portable `data.yaml`. Because hardlinks share image bytes, **do not edit either set of image files in place**. Copy images first if later pixel editing is needed. The prepared directory can be copied/uploaded as a normal self-contained dataset. Never merge the test split into training.

Raw and prepared images, model checkpoints, generated runtime paths, caches, and training runs are intentionally excluded from GitHub. Audit tables and run instructions are retained. See [perception baseline instructions](../docs/perception_baseline.md) for training and evaluation.

**Manual label review required:** visual checks found clear class/text inconsistencies in a supplied chart. See [the concrete review records](../results/semantic_annotation_review.csv). Structural validation does not establish semantic truth; no semantic relabeling was performed.

## Group-aware split (supersedes the first-pass split for future experiments)

`data/laundry_symbols_clean/` is a separately prepared, gitignored dataset with preserved images/labels and new group-aware allocation. See [the pre-training integrity report](../results/pretraining_integrity_report.md), [split manifest](../results/clean_split_manifest.csv), and [49-class counts](../results/clean_class_counts.csv). No semantic corrections were applied. Use this YAML and a fresh `results/clean_baseline/` directory in future runs; old prediction/GT artifacts refer to the original split.
