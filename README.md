# LungLens.AI
An ML chest X-ray classifier. Each stage trains three models (KNN, a scratch CNN and a fine-tuned ResNet-18) on 128×128 grayscale X-rays, and a local web app runs them on any X-ray you upload.

| Folder | What's in it |
| --- | --- |
| `MS1/`, `MS2/`, `Final/` | Training notebooks for Milestone 1, Milestone 2 and the final stage |
| `data/` | Frozen train/val/test splits: `splits.csv` (Milestones 1–2) and `splits_stage3.csv` (final) |
| `app/` | The web app (FastAPI backend, HTML/CSS/JS page) and the KNN data builder |
| `models/` | Trained weights the web app loads |
| `test_images/` | 28 labelled test-split X-rays to try in the web app |

## Training notebooks

The models were trained in Google Colab on a T4 GPU; you don't need to rerun them to use the web app.

| Notebook | Stage | Dataset | Saves |
| --- | --- | --- | --- |
| `MS1/MS1_LungLens.ipynb` | Milestone 1: normal or pneumonia | Kaggle chest-xray-pneumonia | `resnet18_m1.pt`, `scratch_cnn_m1.pt`, and makes `splits.csv` |
| `MS2/MS2_LungLens.ipynb` | Milestone 2: tuned 2-class, then normal/bacterial/viral | Kaggle chest-xray-pneumonia | `*_binary_tuned.pt`, `*_stage2.pt` |
| `Final/Final_LungLens.ipynb` | Final: normal/COVID-19/lung opacity/viral pneumonia | COVID-19 Radiography Database | `*_stage3.pt`, and makes `splits_stage3.csv` |

To rerun one, open it in Colab, choose a GPU runtime (Runtime > Change runtime type) and run all cells. Each notebook downloads its dataset with kagglehub; Colab already has the other libraries. MS1 saves its weights in the Colab session's working folder (download them before the session ends). MS2 and Final mount Google Drive and save their weights, figures and result CSVs there (`MyDrive/LungLens_MS2`, `MyDrive/LungLens_Final`). Copy any `.pt` files into `models/` to use them in the web app.

## Web app

A local web page for running the trained models on a chest X-ray. Pick a **model set** (one milestone's models: Milestone 1 with 2 classes, Milestone 2 with 2 or 3 classes, or the final with 4 classes) and a model (ResNet-18, Scratch CNN or KNN). **All models** runs every model in the set on the same X-ray, and **Every model, all milestones** runs all of them, so you can see how each milestone's models differ.

### Setup (once)

1. **Model files:** the trained weights (`.pt` files, about 175 MB in all) are included in `models/`, so cloning the repo is enough to run every ResNet-18 and Scratch CNN. The KNN training images (`.npz` files) are not included because they're too large for GitHub; build them yourself (see below) if you want the KNN models. A set or model whose files are missing shows up greyed out.

   | Model set | Files |
   | --- | --- |
   | Final: normal, COVID-19, lung opacity, viral pneumonia | `resnet18_stage3.pt`, `scratch_cnn_stage3.pt`, `knn_train_stage3.npz` |
   | Milestone 2: normal, bacterial, viral | `resnet18_stage2.pt`, `scratch_cnn_stage2.pt`, `knn_train.npz` |
   | Milestone 2: normal or pneumonia (tuned) | `resnet18_binary_tuned.pt`, `scratch_cnn_binary_tuned.pt`, `knn_train.npz` |
   | Milestone 1: normal or pneumonia | `resnet18_m1.pt`, `scratch_cnn_m1.pt`, `knn_train.npz` |

   The `.npz` files are the KNN training images (see below); they're the only files you have to make yourself.
2. **Python environment** (tested with Python 3.12), from the repo root:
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

Open http://localhost:8000, choose a model set and a model, then drop in, choose or paste an X-ray. Stop the server with Ctrl+C.

### Test images

`test_images/` has 28 X-rays to try, all from the **test** splits, so no model saw them during training or tuning. Each file is named after its true label:

| Folder | Use with | Images |
| --- | --- | --- |
| `test_images/milestones/` | Milestone 1 and 2 model sets | 4 each of `NORMAL`, `BACTERIA`, `VIRUS` (for the 2-class sets, `BACTERIA` and `VIRUS` both mean `PNEUMONIA`) |
| `test_images/final/` | Final model set | 4 each of `NORMAL`, `COVID`, `LUNG_OPACITY`, `VIRAL_PNEUMONIA` |

`test_images/labels.csv` lists every file's true label and its path in the original dataset. To try more, use any row with `new_split` = `test` in `data/splits.csv` (milestones) or `split` = `test` in `data/splits_stage3.csv` (final).

The models were trained on these two datasets only, so X-rays from other sources (for example, from the internet) give much less reliable results. See the write-up's Limitations section.

The test images come from:
- **Chest X-Ray Images (Pneumonia)** (Kaggle, paultimothymooney/chest-xray-pneumonia): Kermany, D., Zhang, K. and Goldbaum, M., 2018. Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification. Mendeley Data, v2.
- **COVID-19 Radiography Database** (Kaggle, tawsifurrahman/covid19-radiography-database), whose authors ask that these be cited: Chowdhury, M.E.H. et al., 2020. Can AI help in screening Viral and COVID-19 pneumonia? IEEE Access, 8, pp. 132665–132676; and Rahman, T. et al., 2020. Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images. arXiv:2012.02238.

### Building the KNN training data

KNN has no weights; it compares a new X-ray to every training X-ray, so it needs the training images. `app/build_knn_data.py` packs them with the same preprocessing and order as the notebooks' `X_train`:

```
python -m app.build_knn_data             # milestones -> models/knn_train.npz (~56 MB, downloads ~2.3 GB)
python -m app.build_knn_data --stage 3   # final      -> models/knn_train_stage3.npz (~200 MB, downloads the COVID-19 dataset)
```

Each one downloads its dataset with kagglehub and takes a few minutes. Add `--data-root /path/to/dataset` to use a copy you already have. The results stay out of git (`knn_train_stage3.npz` is over GitHub's 100 MB file limit). The final KNN uses about 1 GB of memory once it's loaded (only when you pick it).

### How it works

- `app/model.py`: the notebooks' model classes and preprocessing (grayscale, 128×128, scaled to [0, 1]), the list of model sets and models, and `classify()`. Prediction rules match the notebooks: sigmoid with a 0.5 cutoff for 2 classes, softmax/argmax for 3+, `predict_proba` for KNN.
- `app/server.py`: serves the page. `POST /api/predict` runs one model; `POST /api/compare` runs every available model in a set (or `set=all` for every set).
- `app/static/`: the page (HTML, CSS, JS). It builds its menus from `GET /api/models`, so it never needs editing for new models.

### Adding a model or milestone

1. For a new milestone or set of classes, add a `ModelSet` to `MODEL_SETS` in `app/model.py`, with the class names in the same order as the models' outputs.
2. Add a `ModelSpec` to `MODELS` for each model: its set, display name, `.pt` file, a `build` function that returns the empty architecture (or `kind="knn"` with `k`), and its test scores.
3. If an architecture is new, copy its class from the notebook into `app/model.py`. For a KNN on a new dataset, add a stage to `STAGES` in `app/build_knn_data.py`.
4. Put the files in `models/` (keep `.pt` files under GitHub's 100 MB limit) and restart the server. The new set shows up in the menu and in the "every model" comparison.
