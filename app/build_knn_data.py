"""Build the training data the web app's KNN models need.

KNN has no trained weights to save: it predicts by comparing a new X-ray to every
training X-ray. So instead of a .pt file, the app needs the training images
themselves, preprocessed exactly like the notebook's X_train: grayscale, 128x128,
stored as uint8 (the app divides by 255 when it loads them, which gives exactly
the notebook's float32 values), in the same row order as the splits file.

  --stage 2 (default): Kaggle chest-xray-pneumonia, data/splits.csv
      4127 training images -> models/knn_train.npz (~56 MB)
      labels 0 = NORMAL, 1 = BACTERIA, 2 = VIRUS (the M1/M2 KNNs use these)
  --stage 3: Kaggle COVID-19 Radiography Database, data/splits_stage3.csv
      14815 training images -> models/knn_train_stage3.npz (~200 MB)
      labels 0 = NORMAL, 1 = COVID, 2 = LUNG_OPACITY, 3 = VIRAL_PNEUMONIA (the final KNN)

Usage, from the repo root:
    python -m app.build_knn_data                    # stage 2, downloads the dataset with kagglehub
    python -m app.build_knn_data --stage 3          # final, downloads the COVID-19 dataset
    python -m app.build_knn_data --stage 3 --data-root /path/to/COVID-19_Radiography_Dataset

Only needs to be run once per stage; the results are git-ignored, so share them on Drive.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from app.model import IMG_X, IMG_Y, KNN_DATA_FILE, KNN_DATA_FILE_STAGE3, MODELS_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent


def stage2_label(row) -> int:
    """Same as to_label3() in the MS2 notebook."""
    if row["label"] == "NORMAL":
        return 0
    return 1 if "bacteria" in row["filename"].lower() else 2


STAGE3_LABELS = {"Normal": 0, "COVID": 1, "Lung_Opacity": 2, "Viral Pneumonia": 3}

STAGES = {
    2: dict(dataset="paultimothymooney/chest-xray-pneumonia",
            splits=REPO_ROOT / "data" / "splits.csv", split_col="new_split",
            label=stage2_label, out=KNN_DATA_FILE, expected=4127,
            marker="train/NORMAL"),          # folder that identifies the dataset root
    3: dict(dataset="tawsifurrahman/covid19-radiography-database",
            splits=REPO_ROOT / "data" / "splits_stage3.csv", split_col="split",
            label=lambda row: STAGE3_LABELS[row["label"]], out=KNN_DATA_FILE_STAGE3, expected=14815,
            marker="COVID/images"),
}


def load_image_uint8(path: Path) -> np.ndarray:
    """The notebook's load_image() without the final / 255 (done at load time in the app)."""
    img = Image.open(path)
    img = img.convert("L")
    img = img.resize((IMG_X, IMG_Y))
    return np.asarray(img, dtype=np.uint8)


def find_root(base: Path, marker: str) -> Path:
    """The folder under base that contains `marker` (kagglehub nests datasets a level or two deep)."""
    for candidate in [base, *sorted(p for p in base.rglob("*") if p.is_dir())]:
        if (candidate / marker).is_dir():
            return candidate
    raise SystemExit(f"Couldn't find a folder containing {marker} under {base}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=sorted(STAGES), default=2)
    parser.add_argument("--data-root", type=Path, help="dataset folder (default: download with kagglehub)")
    parser.add_argument("--splits", type=Path, help="splits CSV (default: the stage's file in data/)")
    parser.add_argument("--out", type=Path, help="output file (default: the stage's file in models/)")
    args = parser.parse_args()
    cfg = STAGES[args.stage]

    if args.data_root is None:
        import kagglehub

        base = Path(kagglehub.dataset_download(cfg["dataset"]))
    else:
        base = args.data_root
    data_root = find_root(base, cfg["marker"])
    print("Dataset:", data_root)

    df = pd.read_csv(args.splits or cfg["splits"])
    train = df[df[cfg["split_col"]] == "train"]
    if len(train) != cfg["expected"]:
        print(f"Warning: expected {cfg['expected']} training rows, found {len(train)}")

    X = np.stack([load_image_uint8(data_root / p) for p in train["filepath"]])
    y = train.apply(cfg["label"], axis=1).to_numpy().astype(np.int8)

    out = args.out or MODELS_DIR / cfg["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y)
    print(f"Saved {out}: X {X.shape}, class counts {np.bincount(y).tolist()} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
