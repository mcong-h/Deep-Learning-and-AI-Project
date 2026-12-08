"""Colab-oriented weighted ResNet18 experiment. Input CSV uses absolute image paths."""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import Dataset, DataLoader

from common import LABELS, device_choice, image_transform, make_model


class WashDataset(Dataset):
    def __init__(self, frame, training=False):
        self.frame = frame.reset_index(drop=True)
        self.transform = image_transform(training)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            x = self.transform(image.convert("RGB"))
        y = torch.tensor(row[LABELS].to_numpy(dtype=np.float32))
        return x, y


@torch.no_grad()
def validation_f1(model, loader, device):
    model.eval()
    scores, labels = [], []
    for images, target in loader:
        scores.append(torch.sigmoid(model(images.to(device))).cpu())
        labels.append(target)
    probabilities = torch.cat(scores).numpy()
    y_true = torch.cat(labels).numpy()
    return float(f1_score(y_true, probabilities >= 0.5, average="micro", zero_division=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--output", default="results/new_dataset")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    root = Path(args.data_dir)
    train = pd.read_csv(root / "train_split.csv")
    valid = pd.read_csv(root / "val_split.csv")
    for data in (train, valid):
        missing = set(["image_path"] + LABELS) - set(data.columns)
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        if not data["image_path"].map(lambda p: Path(p).is_file()).all():
            raise FileNotFoundError("CSV contains missing image paths")

    device = device_choice()
    train_loader = DataLoader(WashDataset(train, True), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(WashDataset(valid), batch_size=args.batch_size)
    model = make_model(pretrained=True)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("layer4.") or name.startswith("fc.")
    model = model.to(device)

    positive = train[LABELS].sum().to_numpy(dtype=float)
    weights = np.clip((len(train) - positive) / np.maximum(positive, 1), 1, 5)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=1e-3)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best, bad, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.bn1.eval()
        model.layer1.eval()
        model.layer2.eval()
        model.layer3.eval()
        loss_total = 0.0
        for images, target in train_loader:
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), target)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(images)
        f1 = validation_f1(model, val_loader, device)
        history.append({"epoch": epoch, "weighted_train_BCE": loss_total / len(train),
                        "val_micro_F1_at_0.5": f1})
        print(f"Epoch {epoch:02d} | weighted train BCE={loss_total/len(train):.4f} | val micro F1={f1:.4f}", flush=True)
        if f1 > best + 1e-6:
            best, bad = f1, 0
            torch.save({"model_state_dict": model.state_dict(), "labels": LABELS,
                        "best_val_f1": best}, output / "washing_model.pt")
        else:
            bad += 1
        if bad >= args.patience:
            print("Early stopping")
            break
    pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
    print("Best validation F1:", best)


if __name__ == "__main__":
    main()
