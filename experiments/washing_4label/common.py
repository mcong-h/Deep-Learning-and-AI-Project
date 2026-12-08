"""Shared ResNet18 recognition model and transforms for four washing labels."""
import json
from pathlib import Path
import torch
from torch import nn
from torchvision import models, transforms

LABELS = ["30C", "40C", "hand_wash", "DN_wash"]


def image_transform(training=False):
    steps = [transforms.Resize((224, 224))]
    if training:
        steps += [transforms.RandomRotation(7),
                  transforms.ColorJitter(brightness=0.12, contrast=0.12)]
    return transforms.Compose(steps + [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def device_choice():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(pretrained=False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    return model


def load_model(path):
    device = device_choice()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["labels"] != LABELS:
        raise ValueError("Checkpoint labels differ from four washing labels")
    model = make_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), device


def read_temperature(path):
    return float(json.loads(Path(path).read_text())["temperature"])
