# LungLens.AI
A ML chest X-ray classifier

## Web app

A local web page for running the trained models on a single X-ray.

1. Put the MS2 weight files from the `LungLens_MS2` Drive folder in `models/` (see `models/README.md`).
2. Install the requirements (a virtual environment is a good idea):
   ```
   pip install -r app/requirements.txt
   ```
3. From the repo root, start the server:
   ```
   python -m app.server
   ```
4. Open http://localhost:8000, pick normal vs pneumonia or normal / bacterial / viral, pick a model, then drop in (or choose, or paste) an X-ray image.

The app uses the same preprocessing and prediction rules as the MS2 notebook (grayscale, 128×128, scaled to [0, 1]; sigmoid with a 0.5 cutoff for binary, softmax/argmax for stage 2). Model loading lives in `app/model.py`. If a model's architecture or file name changes, that's the only file to update.
