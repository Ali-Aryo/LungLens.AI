"""Build models/knn_train.npz, the training data the web app's KNN models need.

KNN has no trained weights to save: it predicts by comparing a new X-ray to every
training X-ray. So instead of a .pt file, the app needs the training images
themselves, preprocessed exactly like the notebook's X_train.

This packs the 4127 training images (new_split == "train" in data/splits.csv, in
the same row order as the notebook) as 128x128 uint8 arrays plus their stage 2
labels (0 = NORMAL, 1 = BACTERIA, 2 = VIRUS). The app divides by 255 when it
loads them, which gives exactly the notebook's float32 X_train.

Usage, from the repo root:
    python -m app.build_knn_data                         # downloads the dataset with kagglehub
    python -m app.build_knn_data --data-root /path/to/chest_xray

--data-root is the dataset's chest_xray folder (the one containing train/ test/ val/).
Only needs to be run once; the result is ~56 MB and git-ignored, so share it on Drive.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from app.model import IMG_X, IMG_Y, KNN_DATA_FILE, MODELS_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET = "paultimothymooney/chest-xray-pneumonia"
EXPECTED_TRAIN = 4127


def to_label3(row) -> int:
    """Same as to_label3() in the MS2 notebook."""
    if row["label"] == "NORMAL":
        return 0
    return 1 if "bacteria" in row["filename"].lower() else 2


def load_image_uint8(path: Path) -> np.ndarray:
    """The notebook's load_image() without the final / 255 (done at load time in the app)."""
    img = Image.open(path)
    img = img.convert("L")
    img = img.resize((IMG_X, IMG_Y))
    return np.asarray(img, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, help="dataset chest_xray folder (default: download with kagglehub)")
    parser.add_argument("--splits", type=Path, default=REPO_ROOT / "data" / "splits.csv")
    parser.add_argument("--out", type=Path, default=MODELS_DIR / KNN_DATA_FILE)
    args = parser.parse_args()

    data_root = args.data_root
    if data_root is None:
        import kagglehub

        data_root = Path(kagglehub.dataset_download(DATASET)) / "chest_xray"
    print("Dataset:", data_root)

    df = pd.read_csv(args.splits)
    train = df[df["new_split"] == "train"]
    if len(train) != EXPECTED_TRAIN:
        print(f"Warning: expected {EXPECTED_TRAIN} training rows, found {len(train)}")

    X = np.stack([load_image_uint8(data_root / p) for p in train["filepath"]])
    y3 = train.apply(to_label3, axis=1).to_numpy().astype(np.int8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, y3=y3)
    print(f"Saved {args.out}: X {X.shape}, class counts {np.bincount(y3).tolist()} "
          f"({args.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
