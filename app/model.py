"""Model loading + prediction for the web app.

Everything the UI knows about comes from MODEL_SETS and MODELS below:
  - a model set is one milestone's group of models that share the same classes
    (e.g. Milestone 2: normal / bacteria / virus)
  - a model is one trained classifier in a set (a PyTorch .pt file or a KNN)

To add a model, append a ModelSpec to MODELS. To add a milestone or a new set of
classes (e.g. the final's 4 classes), add a ModelSet to MODEL_SETS and point the
new models at it. The frontend builds its menus from /api/models, so no UI
changes are needed either way.

The model classes, preprocessing and prediction rules are copied from the
MS1 / MS2 notebooks so the saved weights load without key mismatches:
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
KNN_DATA_FILE = "knn_train.npz"                # stage 1/2 training images, made by app/build_knn_data.py
KNN_DATA_FILE_STAGE3 = "knn_train_stage3.npz"  # final (stage 3) training images, build_knn_data.py --stage 3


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
class ModelSet:
    name: str            # shown in the UI's model set menu
    classes: tuple       # class names, in the same order as the models' outputs


@dataclass(frozen=True)
class ModelSpec:
    id: str
    set: str                                    # key into MODEL_SETS
    name: str                                   # shown in the UI
    kind: str                                   # "torch" or "knn"
    file: str                                   # weights file (or the KNN training data) in models/
    build: Optional[Callable[[], nn.Module]] = None   # torch only: returns the empty architecture
    k: Optional[int] = None                     # knn only: number of neighbours
    label_map: Optional[Callable] = None        # knn only: labels stored in the training data -> this set's labels
    metrics_source: Optional[str] = None
    metrics: Optional[tuple] = field(default=None)    # ((label, value), ...) shown in the UI


# Listed newest first; the UI opens on the first set that has its files in models/.
MODEL_SETS = {
    # class order = the final notebook's confusion matrices / stage3_test_results.csv
    "final_4class": ModelSet("Final: normal, COVID-19, lung opacity or viral pneumonia",
                             ("NORMAL", "COVID", "LUNG_OPACITY", "VIRAL_PNEUMONIA")),
    "m2_3class": ModelSet("Milestone 2: normal, bacterial or viral", ("NORMAL", "BACTERIA", "VIRUS")),  # = CLASSES3
    "m2_2class": ModelSet("Milestone 2: normal or pneumonia (tuned)", ("NORMAL", "PNEUMONIA")),
    "m1_2class": ModelSet("Milestone 1: normal or pneumonia", ("NORMAL", "PNEUMONIA")),
}

FINAL_TEST = "Test set (3,175 images), stage3_test_results.csv"
M2_3CLASS_TEST = "Test set (897 images), stage2_test_results.csv"
M2_2CLASS_TEST = "Test set (897 images), binary_test_results.csv"
# M1 weights were re-made by re-running MS1_LungLens.ipynb (same seeds and split) on Dec 6, 2026,
# so these are that run's m1_results.csv; they differ slightly from the M1 report's numbers.
M1_VAL = "Validation set (832 images), m1_results.csv from the Dec 6 re-run. M1 had no test set run"

# label maps for KNN. knn_train.npz stores stage 2 labels (0 normal, 1 bacteria, 2 virus);
# knn_train_stage3.npz stores the final's labels in MODEL_SETS["final_4class"] order.
SAME_LABELS = lambda y: y
STAGE2_LABELS = SAME_LABELS
PNEUMONIA_LABELS = lambda y3: (y3 > 0).astype(int)  # bacteria or virus -> pneumonia

MODELS = [
    # --- Final: normal / COVID / lung opacity / viral pneumonia (COVID-19 Radiography dataset) ---
    ModelSpec("final_4class_resnet", "final_4class", "ResNet-18", "torch", "resnet18_stage3.pt",
              build=lambda: ResNetXray(n_out=4),
              metrics_source=FINAL_TEST,
              metrics=(("Accuracy", 0.942), ("Macro F1", 0.948), ("Macro AUC", 0.992),
                       ("Normal recall", 0.964), ("COVID-19 recall", 0.948),
                       ("Lung opacity recall", 0.898), ("Viral pneumonia recall", 0.950))),
    ModelSpec("final_4class_cnn", "final_4class", "Scratch CNN", "torch", "scratch_cnn_stage3.pt",
              build=lambda: SmallCNN(n_out=4),
              metrics_source=FINAL_TEST,
              metrics=(("Accuracy", 0.862), ("Macro F1", 0.869), ("Macro AUC", 0.972),
                       ("Normal recall", 0.844), ("COVID-19 recall", 0.878),
                       ("Lung opacity recall", 0.864), ("Viral pneumonia recall", 0.955))),
    ModelSpec("final_4class_knn", "final_4class", "KNN (k=9)", "knn", KNN_DATA_FILE_STAGE3, k=9,
              label_map=SAME_LABELS,
              metrics_source=FINAL_TEST,
              metrics=(("Accuracy", 0.787), ("Macro F1", 0.777), ("Macro AUC", 0.926),
                       ("Normal recall", 0.872), ("COVID-19 recall", 0.618),
                       ("Lung opacity recall", 0.726), ("Viral pneumonia recall", 0.876))),

    # --- Milestone 2: normal / bacteria / virus ---
    ModelSpec("m2_3class_resnet", "m2_3class", "ResNet-18", "torch", "resnet18_stage2.pt",
              build=lambda: ResNetXray(n_out=3),
              metrics_source=M2_3CLASS_TEST,
              metrics=(("Accuracy", 0.839), ("Macro F1", 0.833), ("Macro AUC", 0.943),
                       ("Normal recall", 0.983), ("Bacteria recall", 0.843), ("Virus recall", 0.684))),
    ModelSpec("m2_3class_cnn", "m2_3class", "Scratch CNN", "torch", "scratch_cnn_stage2.pt",
              build=lambda: SmallCNN(n_out=3),
              metrics_source=M2_3CLASS_TEST,
              metrics=(("Accuracy", 0.818), ("Macro F1", 0.803), ("Macro AUC", 0.922),
                       ("Normal recall", 0.929), ("Bacteria recall", 0.883), ("Virus recall", 0.584))),
    ModelSpec("m2_3class_knn", "m2_3class", "KNN (k=9)", "knn", KNN_DATA_FILE, k=9,
              label_map=STAGE2_LABELS,
              metrics_source=M2_3CLASS_TEST,
              metrics=(("Accuracy", 0.766), ("Macro F1", 0.745), ("Macro AUC", 0.882),
                       ("Normal recall", 0.792), ("Bacteria recall", 0.894), ("Virus recall", 0.502))),

    # --- Milestone 2: normal / pneumonia, tuned ---
    ModelSpec("m2_2class_resnet", "m2_2class", "ResNet-18", "torch", "resnet18_binary_tuned.pt",
              build=lambda: ResNetXray(n_out=1),
              metrics_source=M2_2CLASS_TEST,
              metrics=(("Accuracy", 0.982), ("Macro F1", 0.977), ("AUC", 0.997),
                       ("Normal recall", 0.967), ("Pneumonia recall", 0.988))),
    ModelSpec("m2_2class_cnn", "m2_2class", "Scratch CNN", "torch", "scratch_cnn_binary_tuned.pt",
              build=lambda: SmallCNN(n_out=1),
              metrics_source=M2_2CLASS_TEST,
              metrics=(("Accuracy", 0.963), ("Macro F1", 0.953), ("AUC", 0.991),
                       ("Normal recall", 0.933), ("Pneumonia recall", 0.974))),
    ModelSpec("m2_2class_knn", "m2_2class", "KNN (k=3)", "knn", KNN_DATA_FILE, k=3,
              label_map=PNEUMONIA_LABELS,
              metrics_source=M2_2CLASS_TEST,
              metrics=(("Accuracy", 0.924), ("Macro F1", 0.896), ("AUC", 0.948),
                       ("Normal recall", 0.758), ("Pneumonia recall", 0.985))),

    # --- Milestone 1: normal / pneumonia, untuned ---
    # Same architectures as the M2 2-class models, just the M1 weights. The M1 KNN is the
    # same model as the M2 one (k=3 was kept), listed here so M1 can be compared as a whole.
    ModelSpec("m1_2class_resnet", "m1_2class", "ResNet-18", "torch", "resnet18_m1.pt",
              build=lambda: ResNetXray(n_out=1),
              metrics_source=M1_VAL,
              metrics=(("Accuracy", 0.974), ("Macro F1", 0.967),
                       ("Normal recall", 0.923), ("Pneumonia recall", 0.993))),
    ModelSpec("m1_2class_cnn", "m1_2class", "Scratch CNN", "torch", "scratch_cnn_m1.pt",
              build=lambda: SmallCNN(n_out=1),
              metrics_source=M1_VAL,
              metrics=(("Accuracy", 0.945), ("Macro F1", 0.932),
                       ("Normal recall", 0.906), ("Pneumonia recall", 0.960))),
    ModelSpec("m1_2class_knn", "m1_2class", "KNN (k=3)", "knn", KNN_DATA_FILE, k=3,
              label_map=PNEUMONIA_LABELS,
              metrics_source=M1_VAL,
              metrics=(("Accuracy", 0.917), ("Macro F1", 0.892),
                       ("Normal recall", 0.773), ("Pneumonia recall", 0.973))),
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
    """Training images as the notebook's X_train (n, 16384) float32 in [0, 1], plus their labels.
    (The final's file is ~1 GB in memory once loaded, so it's only loaded when a final KNN is used.)"""
    data = np.load(path)
    X = data["X"].reshape(len(data["X"]), -1).astype(np.float32)
    X /= 255.0  # in place: same values as the notebook's / 255.0, without a second copy in memory
    y = data["y"] if "y" in data else data["y3"]  # first knn_train.npz used the name y3
    return X, y.astype(int)


def load_knn(model_id: str):
    spec = MODELS_BY_ID[model_id]
    return fit_knn(weights_path(spec), spec.k, spec.label_map)


@lru_cache(maxsize=None)
def fit_knn(path: Path, k: int, label_map):
    """Cached by (data, k, labels), so identical KNNs (e.g. M1's and M2's 2-class k=3) share one fit."""
    from sklearn.neighbors import KNeighborsClassifier

    X, y = load_knn_data(path)
    return KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X, label_map(y))


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def preprocess(img: Image.Image) -> np.ndarray:
    """Same steps as load_image() in the notebook: grayscale -> 128x128 -> float32 in [0, 1]."""
    img = img.convert("L")
    img = img.resize((IMG_X, IMG_Y))
    return np.asarray(img, dtype=np.float32) / 255.0


def class_probabilities(spec: ModelSpec, arr: np.ndarray) -> np.ndarray:
    """One probability per class, in MODEL_SETS[spec.set].classes order."""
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
    classes = MODEL_SETS[spec.set].classes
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
