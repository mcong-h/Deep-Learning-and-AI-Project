"""Fit one validation-only temperature to four independent sigmoid logits."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import load_model
from train import WashDataset


@torch.no_grad()
def collect_logits(model, loader, device):
    outputs, targets = [], []
    for images, y in loader:
        outputs.append(model(images.to(device)).cpu())
        targets.append(y)
    return torch.cat(outputs), torch.cat(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model, device = load_model(args.checkpoint)
    logits, y = collect_logits(
        model, DataLoader(WashDataset(pd.read_csv(args.val_csv)), batch_size=16), device)

    log_t = nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.LBFGS([log_t], lr=0.2, max_iter=80)
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        loss = loss_fn(logits / log_t.exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.detach().exp().clamp(0.1, 10.0))
    print("Validation BCE before:", round(loss_fn(logits, y).item(), 4))
    print("Validation BCE after:", round(loss_fn(logits / temperature, y).item(), 4))
    print("Temperature:", round(temperature, 4))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"temperature": temperature}, indent=2))


if __name__ == "__main__":
    main()
