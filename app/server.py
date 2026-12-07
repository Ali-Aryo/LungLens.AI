"""Small FastAPI server for the LungLens web UI.

Run from the repo root:
    python -m app.server
then open http://localhost:8000

Endpoints:
    GET  /api/models    model sets + models the UI can offer (built from app/model.py)
    POST /api/predict   form fields: file (image), model (model id) -> one prediction
    POST /api/compare   form fields: file (image), set (set id, or "all" for every milestone)
                        -> every available model's prediction
"""

import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app import model as lung

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app = FastAPI(title="LungLens.AI")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
def list_models():
    return {
        "sets": [{"id": sid, "name": ms.name, "classes": list(ms.classes)} for sid, ms in lung.MODEL_SETS.items()],
        "models": [
            {
                "id": m.id,
                "set": m.set,
                "name": m.name,
                "kind": m.kind,
                "file": m.file,
                "available": lung.is_available(m),
                "metrics_source": m.metrics_source,
                "metrics": m.metrics,
            }
            for m in lung.MODELS
        ],
    }


async def read_image(file: UploadFile) -> Image.Image:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 15 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file isn't an image we can read. Use a JPEG or PNG.")


def missing_message(spec) -> str:
    if spec.kind == "knn":
        return f"{spec.file} not found in {lung.MODELS_DIR}. Build it with: python -m app.build_knn_data"
    return (f"Weights file {spec.file} not found in {lung.MODELS_DIR}. "
            "Download it from the Drive (Assets + Weights) into the models/ folder.")


def run_model(spec, img) -> dict:
    try:
        return lung.classify(spec.id, img)
    except RuntimeError as e:
        # usually a state_dict mismatch, i.e. the notebook architecture changed
        raise HTTPException(500, f"Couldn't run {spec.name} ({spec.file}): {e}")


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form(...)):
    spec = lung.MODELS_BY_ID.get(model)
    if spec is None:
        raise HTTPException(400, f"Unknown model '{model}'.")
    if not lung.is_available(spec):
        raise HTTPException(404, missing_message(spec))
    img = await read_image(file)
    return run_model(spec, img)


@app.post("/api/compare")
async def compare(file: UploadFile = File(...), set: str = Form(...)):
    if set != "all" and set not in lung.MODEL_SETS:
        raise HTTPException(400, f"Unknown model set '{set}'.")
    specs = [m for m in lung.MODELS if (set == "all" or m.set == set) and lung.is_available(m)]
    if not specs:
        raise HTTPException(404, "No models for this set are in the models/ folder yet.")
    img = await read_image(file)
    return {"set": set, "results": [run_model(spec, img) for spec in specs]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=False)
