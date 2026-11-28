"""Model loading for the web app.

The UI only depends on classify() at the bottom of this file:

    classify(model_id, PIL image) -> {"label": str, "probabilities": {class_name: prob, ...}}

The model classes, preprocessing and prediction rules are copied from the
MS2 notebook so the saved weights load without key mismatches:
  - binary models: 1 output -> sigmoid, PNEUMONIA if > 0.5
  - stage 2 models: 3 outputs -> softmax, argmax over CLASSES3
If the notebook architecture changes, update these to match.
"""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

# same globals as the notebook
IMG_X = 128
IMG_Y = 128
THRESHOLD = 0.5
CLASSES2 = ["NORMAL", "PNEUMONIA"]
CLASSES3 = ["NORMAL", "BACTERIA", "VIRUS"]  # same order as to_label3() in the notebook

MODELS_DIR = Path(os.environ.get("LUNGLENS_MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))


class ResNetXray(nn.Module):
    """Pretrained ResNet-18 adapted to 1-channel X-rays."""

    def __init__(self, n_out=1):
        super().__init__()
        # weights=None here: the trained weights come from the .pt file, so there's
        # no need to download the ImageNet weights first like the notebook does
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, n_out)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: (N, 1, 128, 128), values in [0, 1]
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.backbone(x).squeeze(1)


class SmallCNN(nn.Module):
    """CNN from scratch: 4 conv blocks (conv -> batchnorm -> ReLU -> maxpool), then a small classifier."""

    def __init__(self, n_out=1):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                                 nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(0.3), nn.Linear(128, n_out))

    def forward(self, x):  # x: (N, 1, 128, 128) in [0, 1]
        x = (x - 0.5) / 0.5
        return self.classifier(self.features(x)).squeeze(1)


# File names match what the MS2 notebook saves to the LungLens_MS2 Drive folder.
# Binary metrics are from the MS2 test set eval (binary_test_results.csv, 897 images).
# Stage 2 metrics stay None until the stage 2 test eval is done.
MODEL_INFO = {
    "binary_resnet": {
        "task": "binary",
        "arch": "ResNet-18",
        "file": "resnet18_binary_tuned.pt",
        "build": lambda: ResNetXray(n_out=1),
        "metrics_source": "Test set (897 images)",
        "metrics": [("Accuracy", 0.982), ("Macro F1", 0.977), ("AUC", 0.997),
                    ("Normal recall", 0.967), ("Pneumonia recall", 0.988)],
    },
    "binary_cnn": {
        "task": "binary",
        "arch": "Scratch CNN",
        "file": "scratch_cnn_binary_tuned.pt",
        "build": lambda: SmallCNN(n_out=1),
        "metrics_source": "Test set (897 images)",
        "metrics": [("Accuracy", 0.963), ("Macro F1", 0.953), ("AUC", 0.991),
                    ("Normal recall", 0.933), ("Pneumonia recall", 0.974)],
    },
    "stage2_resnet": {
        "task": "stage2",
        "arch": "ResNet-18",
        "file": "resnet18_stage2.pt",
        "build": lambda: ResNetXray(n_out=3),
        "metrics_source": None,
        "metrics": None,
    },
    "stage2_cnn": {
        "task": "stage2",
        "arch": "Scratch CNN",
        "file": "scratch_cnn_stage2.pt",
        "build": lambda: SmallCNN(n_out=3),
        "metrics_source": None,
        "metrics": None,
    },
}

TASKS = {
    "binary": "Normal or pneumonia",
    "stage2": "Normal, bacterial or viral",
}


def weights_path(model_id: str) -> Path:
    return MODELS_DIR / MODEL_INFO[model_id]["file"]


def is_available(model_id: str) -> bool:
    return weights_path(model_id).is_file()


@lru_cache(maxsize=None)
def load_model(model_id: str) -> nn.Module:
    """Build the architecture and load the saved state_dict (loaded once, then cached)."""
    model = MODEL_INFO[model_id]["build"]()
    state = torch.load(weights_path(model_id), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess(img: Image.Image) -> torch.Tensor:
    """Same steps as load_image() in the notebook: grayscale -> 128x128 -> float in [0, 1].
    Returns a (1, 1, IMG_Y, IMG_X) tensor ready for the model."""
    img = img.convert("L")
    img = img.resize((IMG_X, IMG_Y))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).reshape(1, 1, IMG_Y, IMG_X)


def classify(model_id: str, img: Image.Image) -> dict:
    model = load_model(model_id)
    x = preprocess(img)
    with torch.no_grad():
        out = model(x)

    if out.ndim == 1:  # binary: one logit = P(pneumonia)
        p = torch.sigmoid(out).item()
        return {
            "model": model_id,
            "label": "PNEUMONIA" if p > THRESHOLD else "NORMAL",
            "probabilities": {"NORMAL": 1.0 - p, "PNEUMONIA": p},
            "threshold": THRESHOLD,
        }

    probs = torch.softmax(out, dim=1)[0].tolist()  # stage 2: 3 logits
    return {
        "model": model_id,
        "label": CLASSES3[int(np.argmax(probs))],
        "probabilities": dict(zip(CLASSES3, probs)),
        "threshold": None,
    }
