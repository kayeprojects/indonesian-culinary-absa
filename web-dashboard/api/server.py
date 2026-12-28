"""
server.py — FastAPI inference bridge for the React Web Dashboard
=================================================================
Supports two backends seamlessly:
  - Local PyTorch (`inference.py`) — all 30 READY models when local weights exist
  - Lightweight ONNX INT8 (`onnx_engine.py`) — E07, E26, E31, E32 inside 512 MB RAM
    (auto-selected on Render / cloud when `INFERENCE_BACKEND=onnx` or local registry is absent)

Run locally (PyTorch):
    cd web-dashboard/api
    uvicorn server:app --host 127.0.0.1 --port 8000

Run locally (ONNX INT8):
    set INFERENCE_BACKEND=onnx
    uvicorn server:app --host 127.0.0.1 --port 8000
"""
import json
import os
import re
import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

API_DIR = Path(__file__).resolve().parent
ROOT = API_DIR.parent.parent
DASH_DIR = ROOT / "ML-Project-ABSA-LoRA" / "dashboard"
REGISTRY_PATH = ROOT / "ML-Project-ABSA-LoRA" / "deployment_models" / "model_registry.json"

USE_ONNX = os.environ.get("INFERENCE_BACKEND", "").lower() == "onnx" or not REGISTRY_PATH.is_file()

app = FastAPI(title="Sentimen Kuliner Malang Raya — Live Inference API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine = None


def preprocess_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_registry_raw() -> list:
    if USE_ONNX:
        if str(API_DIR) not in sys.path:
            sys.path.insert(0, str(API_DIR))
        from onnx_engine import get_onnx_registry

        return get_onnx_registry()
    if not REGISTRY_PATH.is_file():
        return []
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def get_engine():
    global _engine
    if _engine is None:
        if USE_ONNX:
            if str(API_DIR) not in sys.path:
                sys.path.insert(0, str(API_DIR))
            from onnx_engine import OnnxInferenceEngine

            _engine = OnnxInferenceEngine()
        else:
            if str(DASH_DIR) not in sys.path:
                sys.path.insert(0, str(DASH_DIR))
            from inference import InferenceEngine  # type: ignore

            _engine = InferenceEngine()
    return _engine


class PredictRequest(BaseModel):
    review_text: str
    aspect: str
    model_ids: List[str]


@app.get("/")
def root():
    reg = load_registry_raw()
    ready = sum(1 for r in reg if r.get("status") == "READY")
    return {
        "service": "Sentimen Kuliner Malang Raya API",
        "backend": "onnx" if USE_ONNX else "pytorch",
        "ready_models": ready,
    }


@app.get("/api/health")
def health():
    reg = load_registry_raw()
    ready = sum(1 for r in reg if r.get("status") == "READY")
    return {
        "status": "ok",
        "backend": "onnx" if USE_ONNX else "pytorch",
        "total_models": len(reg),
        "ready_models": ready,
    }


@app.get("/api/models")
def models():
    return [r for r in load_registry_raw() if r.get("status") == "READY"]


@app.post("/api/predict")
def predict(req: PredictRequest):
    cleaned = preprocess_text(req.review_text)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Teks ulasan kosong setelah preprocessing.")
    if not req.model_ids:
        raise HTTPException(status_code=400, detail="Pilih minimal satu model.")
    input_text = f"[ASPECT: {req.aspect}] {cleaned}"
    eng = get_engine()
    results = []
    for eid in req.model_ids:
        try:
            out = eng.predict(eid, input_text)
            results.append(
                {
                    "experiment_id": eid,
                    "prediction": out["prediction"],
                    "confidence": float(out["confidence"]),
                    "probabilities": out["probabilities"],
                    "inference_time_ms": float(out["inference_time_ms"]),
                    "loading_time_seconds": float(out["loading_time_seconds"]),
                }
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{eid}: {exc}") from exc
    return {"input_text": input_text, "backend": "onnx" if USE_ONNX else "pytorch", "results": results}
