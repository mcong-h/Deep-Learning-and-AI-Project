"""Validation-tuned per-label thresholds and test recognition metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, fbeta_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from common import LABELS, load_model, read_temperature
from train import WashDataset
from calibrate import collect_logits


def ece_binary(probs, targets, bins=10):
    errors = []
    for j in range(targets.shape[1]):
        value = 0.0
        for k in range(bins):
            lo, hi = k / bins, (k + 1) / bins
            mask = (probs[:, j] >= lo) & (
                (probs[:, j] < hi) if k < bins - 1 else (probs[:, j] <= hi))
            if mask.any():
                value += mask.mean() * abs(probs[mask, j].mean() - targets[mask, j].mean())
        errors.append(value)
    return float(np.mean(errors))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--test-csv", required=True)
    p.add_argument("--temperature", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model, device = load_model(args.checkpoint)
    temperature = read_temperature(args.temperature)

    def get_data(path):
        logits, y = collect_logits(
            model, DataLoader(WashDataset(pd.read_csv(path)), batch_size=16), device)
        return logits, y.numpy().astype(int)

    val_logits, y_val = get_data(args.val_csv)
    test_logits, y_test = get_data(args.test_csv)

    val_cal = torch.sigmoid(val_logits / temperature).numpy()
    test_raw = torch.sigmoid(test_logits).numpy()
    test_cal = torch.sigmoid(test_logits / temperature).numpy()

    thresholds = {}
    for j, label in enumerate(LABELS):
        beta = 2 if label in ("hand_wash", "DN_wash") else 1
        scores = []
        for threshold in np.arange(0.1, 0.901, 0.05):
            pred = (val_cal[:, j] >= threshold).astype(int)
            scores.append((fbeta_score(y_val[:, j], pred, beta=beta, zero_division=0),
                           float(threshold)))
        best = max(s for s, _ in scores)
        thresholds[label] = round(max(t for s, t in scores if np.isclose(s, best)), 3)

    def metrics(prob, cutoffs):
        pred = np.column_stack([
            (prob[:, j] >= cutoffs[label]).astype(int) for j, label in enumerate(LABELS)])
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, pred, average=None, zero_division=0)
        return {
            "micro_F1": float(f1_score(y_test, pred, average="micro", zero_division=0)),
            "per_class": {
                label: {"precision": float(precision[j]), "recall": float(recall[j]),
                        "f1": float(f1[j]), "support": int(support[j])}
                for j, label in enumerate(LABELS)
            },
        }

    fixed = {k: 0.5 for k in LABELS}
    report = {
        "scope": "Exploratory image-level recognition, not physical laundry safety",
        "temperature": temperature,
        "validation_thresholds": thresholds,
        "raw_ECE": ece_binary(test_raw, y_test),
        "calibrated_ECE": ece_binary(test_cal, y_test),
        "raw_at_0.5": metrics(test_raw, fixed),
        "calibrated_at_0.5": metrics(test_cal, fixed),
        "calibrated_tuned_thresholds": metrics(test_cal, thresholds),
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    (output.parent / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
