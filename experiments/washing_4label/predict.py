"""Export raw/calibrated image-level predictions for downstream planner."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import LABELS, load_model, read_temperature
from train import WashDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-csv", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--temperature", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    frame = pd.read_csv(args.test_csv)
    model, device = load_model(args.checkpoint)
    T = read_temperature(args.temperature)
    loader = DataLoader(WashDataset(frame), batch_size=args.batch_size)
    raw, calibrated = [], []
    with torch.no_grad():
        for image, _ in loader:
            logits = model(image.to(device))
            raw.extend(torch.sigmoid(logits).cpu().numpy())
            calibrated.extend(torch.sigmoid(logits / T).cpu().numpy())
    for j, label in enumerate(LABELS):
        frame["raw_" + label] = [float(row[j]) for row in raw]
        frame["cal_" + label] = [float(row[j]) for row in calibrated]
    path = Path(args.predictions)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print("Saved", len(frame), "image predictions to", path)


if __name__ == "__main__":
    main()
