"""Model loading + prediction for the web app.

Everything the UI knows about comes from TASKS and MODELS below:
  - a task is a set of classes (e.g. normal / bacteria / virus)
  - a model is one trained classifier for a task (a PyTorch .pt file or a KNN)

To add a model, append a ModelSpec to MODELS. To add a new set of classes
(e.g. a 4-class stage for the final), add a Task to TASKS and point the new
models at it. The frontend builds its menus from /api/models, so no UI changes
are needed either way.

The model classes, preprocessing and prediction rules are copied from
MS2/Ali_LungLens_MS2.ipynb so the saved weights load without key mismatches:
  - 2 classes, 1 output  -> sigmoid, positive class if > 0.5
  - 3+ classes           -> softmax, argmax
  - KNN                  -> predict_proba / argmax, fit on the training images
If the notebook architecture changes, update the classes below to match.
"""

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

# same globals as the notebook
IMG_X = 128
IMG_Y = 128
THRESHOLD = 0.5

MODELS_DIR = Path(os.environ.get("LUNGLENS_MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))
KNN_DATA_FILE = "knn_train.npz"  # made by app/build_knn_data.py


# ---------------------------------------------------------------------------
# Architectures (copied from the MS2 notebook)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Task:
    name: str            # shown in the UI
    classes: tuple       # class names, in the same order as the model outputs


@dataclass(frozen=True)
class ModelSpec:
    id: str
    task: str                                   # key into TASKS
    name: str                                   # shown in the UI
    kind: str                                   # "torch" or "knn"
    file: str                                   # weights file (or the KNN training data) in models/
    build: Optional[Callable[[], nn.Module]] = None   # torch only: returns the empty architecture
    k: Optional[int] = None                     # knn only: number of neighbours
    label_map: Optional[Callable] = None        # knn only: stage 2 labels (y3) -> this task's labels
    metrics_source: Optional[str] = None
    metrics: Optional[tuple] = field(default=None)    # ((label, value), ...) shown in the UI


TASKS = {
    "stage2": Task("Normal, bacterial or viral", ("NORMAL", "BACTERIA", "VIRUS")),  # = CLASSES3
    "binary": Task("Normal or pneumonia", ("NORMAL", "PNEUMONIA")),
}

STAGE2_TEST = "Test set (897 images), stage2_test_results.csv"
BINARY_TEST = "Test set (897 images), binary_test_results.csv"

MODELS = [
    # --- stage 2: normal / bacteria / virus ---
    ModelSpec("stage2_resnet", "stage2", "ResNet-18", "torch", "resnet18_stage2.pt",
              build=lambda: ResNetXray(n_out=3),
              metrics_source=STAGE2_TEST,
              metrics=(("Accuracy", 0.839), ("Macro F1", 0.833), ("Macro AUC", 0.943),
                       ("Normal recall", 0.983), ("Bacteria recall", 0.843), ("Virus recall", 0.684))),
    ModelSpec("stage2_cnn", "stage2", "Scratch CNN", "torch", "scratch_cnn_stage2.pt",
              build=lambda: SmallCNN(n_out=3),
              metrics_source=STAGE2_TEST,
              metrics=(("Accuracy", 0.818), ("Macro F1", 0.803), ("Macro AUC", 0.922),
                       ("Normal recall", 0.929), ("Bacteria recall", 0.883), ("Virus recall", 0.584))),
    ModelSpec("stage2_knn", "stage2", "KNN (k=9)", "knn", KNN_DATA_FILE, k=9,
              label_map=lambda y3: y3,
              metrics_source=STAGE2_TEST,
              metrics=(("Accuracy", 0.766), ("Macro F1", 0.745), ("Macro AUC", 0.882),
                       ("Normal recall", 0.792), ("Bacteria recall", 0.894), ("Virus recall", 0.502))),

    # --- binary: normal / pneumonia ---
    ModelSpec("binary_resnet", "binary", "ResNet-18", "torch", "resnet18_binary_tuned.pt",
              build=lambda: ResNetXray(n_out=1),
              metrics_source=BINARY_TEST,
              metrics=(("Accuracy", 0.982), ("Macro F1", 0.977), ("AUC", 0.997),
                       ("Normal recall", 0.967), ("Pneumonia recall", 0.988))),
    ModelSpec("binary_cnn", "binary", "Scratch CNN", "torch", "scratch_cnn_binary_tuned.pt",
              build=lambda: SmallCNN(n_out=1),
              metrics_source=BINARY_TEST,
              metrics=(("Accuracy", 0.963), ("Macro F1", 0.953), ("AUC", 0.991),
                       ("Normal recall", 0.933), ("Pneumonia recall", 0.974))),
    ModelSpec("binary_knn", "binary", "KNN (k=3)", "knn", KNN_DATA_FILE, k=3,
              label_map=lambda y3: (y3 > 0).astype(int),  # bacteria or virus -> pneumonia
              metrics_source=BINARY_TEST,
              metrics=(("Accuracy", 0.924), ("Macro F1", 0.896), ("AUC", 0.948),
                       ("Normal recall", 0.758), ("Pneumonia recall", 0.985))),
]

MODELS_BY_ID = {m.id: m for m in MODELS}


def weights_path(spec: ModelSpec) -> Path:
    return MODELS_DIR / spec.file


def is_available(spec: ModelSpec) -> bool:
    return weights_path(spec).is_file()


# ---------------------------------------------------------------------------
# Loading (each model is loaded once, then cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def load_torch_model(model_id: str) -> nn.Module:
    spec = MODELS_BY_ID[model_id]
    model = spec.build()
    state = torch.load(weights_path(spec), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@lru_cache(maxsize=None)
def load_knn_data(path: Path):
    """Training images as the notebook's X_train (n, 16384) float32 in [0, 1], plus stage 2 labels."""
    data = np.load(path)
    X = data["X"].reshape(len(data["X"]), -1).astype(np.float32) / 255.0
    return X, data["y3"].astype(int)


@lru_cache(maxsize=None)
def load_knn(model_id: str):
    from sklearn.neighbors import KNeighborsClassifier

    spec = MODELS_BY_ID[model_id]
    X, y3 = load_knn_data(weights_path(spec))
    return KNeighborsClassifier(n_neighbors=spec.k, weights="distance").fit(X, spec.label_map(y3))


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def preprocess(img: Image.Image) -> np.ndarray:
    """Same steps as load_image() in the notebook: grayscale -> 128x128 -> float32 in [0, 1]."""
    img = img.convert("L")
    img = img.resize((IMG_X, IMG_Y))
    return np.asarray(img, dtype=np.float32) / 255.0


def class_probabilities(spec: ModelSpec, arr: np.ndarray) -> np.ndarray:
    """One probability per class, in TASKS[spec.task].classes order."""
    if spec.kind == "knn":
        knn = load_knn(spec.id)
        return knn.predict_proba(arr.reshape(1, -1))[0]

    model = load_torch_model(spec.id)
    x = torch.from_numpy(arr).reshape(1, 1, IMG_Y, IMG_X)
    with torch.no_grad():
        out = model(x)
    if out.ndim == 1:  # single logit = P(positive class)
        p = torch.sigmoid(out).item()
        return np.array([1.0 - p, p])
    return torch.softmax(out, dim=1)[0].numpy()


def classify(model_id: str, img: Image.Image) -> dict:
    spec = MODELS_BY_ID[model_id]
    classes = TASKS[spec.task].classes
    probs = class_probabilities(spec, preprocess(img))

    if len(classes) == 2:  # binary: positive class above the 0.5 cutoff (same as argmax, ties -> first class)
        label, threshold = classes[1] if probs[1] > THRESHOLD else classes[0], THRESHOLD
    else:
        label, threshold = classes[int(np.argmax(probs))], None

    return {
        "model": model_id,
        "label": label,
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
        "threshold": threshold,
    }
