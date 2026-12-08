"""Convert nested Roboflow YOLO labels to four-label image-level CSVs.

Example:
    python prepare_yolo_csv.py --dataset "/content/drive/MyDrive/data 2/laundry_symbols_clean" --out data/processed

Preserves train/valid/test as supplied. Never treats missing annotation files as
confirmed all-negative labels. The extra out_of_scope field is descriptive only.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ("30C", "40C", "hand_wash", "DN_wash")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SPLITS = (("train", "train_split.csv"), ("valid", "val_split.csv"), ("test", "test_split.csv"))


def read_class_names(path: Path) -> dict[int, str]:
    # PyYAML is declared in requirements.txt; YAML class IDs must come from the data itself.
    import yaml
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    if isinstance(raw, list):
        return dict(enumerate(raw))
    return {int(k): str(v) for k, v in raw.items()}


def parse_yolo_annotation(path: Path, classes: dict[int, str]) -> dict[str, int]:
    present = {label: 0 for label in LABELS}
    present["out_of_scope"] = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.strip().split()
        if not parts:
            continue
        try:
            class_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: invalid class ID") from exc
        if class_id not in classes:
            raise ValueError(f"{path}:{line_number}: unknown class ID {class_id}")
        name = classes[class_id]
        if name in LABELS:
            present[name] = 1
        else:
            present["out_of_scope"] = 1
    return present


def convert(dataset: Path, out: Path) -> dict:
    if not (dataset / "data.yaml").is_file():
        raise FileNotFoundError(f"No data.yaml in {dataset}")
    classes = read_class_names(dataset / "data.yaml")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for source, output_name in SPLITS:
        image_dir = dataset / source / "images"
        label_dir = dataset / source / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing images/labels in {dataset / source}")
        images = sorted(p for p in image_dir.rglob("*")
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        rows = []
        missing, bad = [], []
        for image in images:
            # Handles train/images/train/x.jpg -> train/labels/train/x.txt.
            relative_path = image.relative_to(image_dir)
            annotation = (label_dir / relative_path).with_suffix(".txt")
            if not annotation.is_file():
                missing.append(str(relative_path))
                continue
            try:
                labels = parse_yolo_annotation(annotation, classes)
            except ValueError as exc:
                bad.append(str(exc))
                continue
            rows.append({"image_path": str(image.resolve()), **labels})
        with (out / output_name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", *LABELS, "out_of_scope"])
            writer.writeheader()
            writer.writerows(rows)
        counts = Counter()
        for item in rows:
            for name in LABELS:
                counts[name] += item[name]
        summary[source] = {"images_found": len(images), "rows_written": len(rows),
                           "missing_annotations": len(missing),
                           "invalid_annotations": len(bad),
                           "positive_images": dict(counts),
                           "missing_examples": missing[:5], "invalid_examples": bad[:5]}
        print(source, json.dumps(summary[source]))
    (out / "dataset_conversion_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    args = p.parse_args()
    convert(args.dataset, args.out)


if __name__ == "__main__":
    main()
