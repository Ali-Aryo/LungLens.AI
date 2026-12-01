# LungLens.AI
A ML chest X-ray classifier

## Web app

A local web page for running the trained models on a chest X-ray. Pick what to check for (normal / bacterial / viral, or normal vs pneumonia) and a model (ResNet-18, Scratch CNN or KNN), or pick **All models** to run every model on the same X-ray and compare their predictions and test scores.

### Setup (once)

1. **PyTorch weights:** download the `.pt` files from the Drive (`Assets + Weights`) into `models/`:
   - `resnet18_stage2.pt`, `scratch_cnn_stage2.pt` (normal / bacterial / viral)
   - `resnet18_binary_tuned.pt`, `scratch_cnn_binary_tuned.pt` (normal vs pneumonia)

   If Drive renamed them to `Copy of ...`, remove that part. Any model without its file shows up greyed out.
2. **KNN training data:** KNN has no weights; it compares a new X-ray to every training X-ray, so it needs the training images. Get `knn_train.npz` from the Drive into `models/` if someone has already made it. Otherwise build it once (see below).
3. **Python environment**, from the repo root:
   ```
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r app/requirements.txt
   ```

### Run it

```
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m app.server
```

Open http://localhost:8000, choose what to check for and a model, then drop in, choose or paste an X-ray. Stop the server with Ctrl+C.

To test on images the models never trained on, use X-rays from the Kaggle dataset whose `new_split` is `test` in `data/splits.csv`.

### Building the KNN training data

`app/build_knn_data.py` packs the 4127 training images (same preprocessing and order as `X_train` in the notebook) into `models/knn_train.npz` (about 56 MB). Easiest in Colab, where the dataset is cached:

```
!pip -q install kagglehub
!git clone -q -b ui https://github.com/Ali-Aryo/LungLens.AI.git
%cd LungLens.AI
!python -m app.build_knn_data
from google.colab import files; files.download("models/knn_train.npz")
```

Locally it also works (`python -m app.build_knn_data` downloads the dataset with kagglehub, about 2.3 GB; takes a few minutes), or point it at a dataset you already have with `--data-root /path/to/chest_xray`. Upload the result to the Drive so nobody else has to build it.

### How it works

- `app/model.py`: the notebook's model classes and preprocessing (grayscale, 128×128, scaled to [0, 1]), the list of tasks and models, and `classify()`. Prediction rules match the notebook: sigmoid with a 0.5 cutoff for 2 classes, softmax/argmax for 3+, `predict_proba` for KNN.
- `app/server.py`: serves the page. `POST /api/predict` runs one model, `POST /api/compare` runs every available model for a task.
- `app/static/`: the page (HTML, CSS, JS). It builds its menus from `GET /api/models`, so it never needs editing for new models.

### Adding a model (e.g. the final's extra classes)

1. If it predicts a new set of classes, add a `Task` to `TASKS` in `app/model.py`, with the class names in the same order as the model's outputs.
2. Add a `ModelSpec` to `MODELS`: its task, display name, `.pt` file, a `build` function that returns the empty architecture (or `kind="knn"` with `k`), and its test scores.
3. If the architecture is new, copy its class from the notebook into `app/model.py`.
4. Put the `.pt` file in `models/` and restart the server. It shows up in the menus and in the All models comparison.

Weight files and `knn_train.npz` are git-ignored; share them through Drive.
