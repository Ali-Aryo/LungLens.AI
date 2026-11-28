"""Small FastAPI server for the LungLens web UI.

Run from the repo root:
    python -m app.server
then open http://localhost:8000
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
        "tasks": lung.TASKS,
        "models": [
            {
                "id": model_id,
                "task": info["task"],
                "arch": info["arch"],
                "file": info["file"],
                "available": lung.is_available(model_id),
                "metrics_source": info["metrics_source"],
                "metrics": info["metrics"],
            }
            for model_id, info in lung.MODEL_INFO.items()
        ],
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form("resnet18")):
    if model not in lung.MODEL_INFO:
        raise HTTPException(400, f"Unknown model '{model}'.")
    if not lung.is_available(model):
        raise HTTPException(
            404,
            f"Weights file {lung.MODEL_INFO[model]['file']} not found in {lung.MODELS_DIR}. "
            "Download it from the LungLens_MS2 Drive folder and put it in the models/ folder.",
        )

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 15 MB.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file isn't an image we can read. Use a JPEG or PNG.")

    try:
        return lung.classify(model, img)
    except RuntimeError as e:
        # usually a state_dict mismatch, i.e. the notebook architecture changed
        raise HTTPException(500, f"Couldn't run {lung.MODEL_INFO[model]['file']}: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=False)
