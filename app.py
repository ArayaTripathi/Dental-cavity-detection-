from contextlib import asynccontextmanager
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from inference import DentalCavityDetector
from preprocessing import (
    PreprocessConfig,
    decode_image_bytes,
    encode_png_base64_url,
    preprocess_xray,
)

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "cavity_best.pt"
CONFIG_PATH = BASE_DIR / "config.json"
METRICS_PATH = BASE_DIR / "evaluation_metrics.json"
METADATA_PATH = BASE_DIR / "run_metadata.json"
STATIC_DIR = BASE_DIR / "static"

detector: Optional[DentalCavityDetector] = None
inference_lock = threading.Lock()


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global detector
    cfg = _load_json(CONFIG_PATH)
    imgsz = int(cfg.get("imgsz", 1024))
    conf = float(cfg.get("confidence_threshold", 0.25))
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Model weights not found at {WEIGHTS_PATH}")
    detector = DentalCavityDetector(
        weights_path=WEIGHTS_PATH,
        imgsz=imgsz,
        confidence=conf,
        device="cpu",
    )
    yield
    detector = None


app = FastAPI(
    title="Dental Cavity X-Ray Detection",
    description="Preprocess panoramic dental X-rays and run YOLO cavity detection.",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok" if detector is not None else "loading",
        "weights": WEIGHTS_PATH.name,
        "device": detector.device if detector else None,
        "imgsz": detector.imgsz if detector else None,
    }


@app.get("/api/model-info")
def model_info():
    return {
        "weights_file": WEIGHTS_PATH.name,
        "config": _load_json(CONFIG_PATH),
        "evaluation_metrics": _load_json(METRICS_PATH),
        "run_metadata": _load_json(METADATA_PATH),
        "disclaimers": [
            "Confidence is the model score, not a calibrated probability of disease.",
            "Trained on the pediatric caries-segmentation source dataset; not validated for all ages.",
            "Have a dentist review outputs; do not present the model as a definitive diagnosis.",
        ],
    }


@app.post("/api/predict")
async def predict_xray(
    file: UploadFile = File(...),
    confidence: float = Form(0.25),
    grayscale_standardize: bool = Form(True),
    apply_clahe: bool = Form(True),
    clahe_clip: float = Form(2.0),
    clahe_grid: int = Form(8),
    denoise: str = Form("bilateral"),
    normalize_contrast: bool = Form(False),
):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    if not (0.05 <= confidence <= 0.95):
        raise HTTPException(status_code=400, detail="Confidence must be between 0.05 and 0.95.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        original_bgr = decode_image_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prep_cfg = PreprocessConfig(
        grayscale_standardize=grayscale_standardize,
        apply_clahe=apply_clahe,
        clahe_clip=clahe_clip,
        clahe_grid=clahe_grid,
        denoise=denoise,
        normalize_contrast=normalize_contrast,
    )
    preprocessed_bgr, prep_meta = preprocess_xray(original_bgr, prep_cfg)

    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cv2.imwrite(str(tmp_path), preprocessed_bgr)
        with inference_lock:
            prev_conf = detector.confidence
            detector.confidence = float(confidence)
            try:
                annotated_bgr, detections = detector.predict(tmp_path)
            finally:
                detector.confidence = prev_conf
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    confidences = [d["confidence"] for d in detections]
    summary = {
        "total_findings": len(detections),
        "max_confidence": round(max(confidences), 5) if confidences else 0.0,
        "mean_confidence": round(sum(confidences) / len(confidences), 5) if confidences else 0.0,
        "inference_time_ms": elapsed_ms,
        "confidence_threshold": round(float(confidence), 3),
        "filename": file.filename or "uploaded_xray.png",
    }

    return JSONResponse(
        {
            "summary": summary,
            "detections": detections,
            "preprocessing": prep_meta,
            "images": {
                "original": encode_png_base64_url(original_bgr),
                "preprocessed": encode_png_base64_url(preprocessed_bgr),
                "annotated": encode_png_base64_url(annotated_bgr),
            },
        }
    )
