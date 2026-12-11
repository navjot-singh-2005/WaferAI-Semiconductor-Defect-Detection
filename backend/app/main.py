from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, File, Form, UploadFile
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from app.api.routes import anomaly, history, model, predict
from app.core.config import (
    CORS_ORIGINS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    OUTPUTS_DIR,
)
from app.database.connection import engine, ensure_schema_migrated, get_db
from app.models.anomaly import anomaly_manager
from app.models.classifier import classifier_manager
from app.schemas.prediction import AnomalyPredictResponse, CompleteInspectionResponse
from app.services.inference import run_anomaly_inference, run_complete_inspection, run_wafer_inference
from app.utils.file_validation import (
    validate_and_read_image,
    validate_optional_threshold,
    validate_semiconductor_domain_bytes,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Migrate/create SQLite tables and load PyTorch models once at startup
    ensure_schema_migrated(engine)
    classifier_manager.load_checkpoint()
    anomaly_manager.load_checkpoint()
    yield


app = FastAPI(
    title="WaferAI Inference & Metrology API",
    description=(
        "Multi-model FastAPI backend powered by the trained WM-811K ResNet18 classifier "
        "(best_wafer_model.pth), PatchCore unsupervised anomaly detection, "
        "Grad-CAM explainability, and SQLite inspection persistence."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

app.include_router(predict.router, prefix="/api/v1")
app.include_router(anomaly.router, prefix="/api/v1")
app.include_router(history.router, prefix="/api/v1")
app.include_router(model.router, prefix="/api/v1")


@app.post("/predict")
async def predict_root(
    file: UploadFile = File(...),
    wafer_id: str = Form("WFR-300-0001A"),
    lot_id: str = Form("LOT-DEFAULT"),
    fab_line: str = Form("FAB-01 / Bay C"),
    process_step: str = Form("ETCH-POLY-04"),
    notes: Optional[str] = Form(None),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    db: Session = Depends(get_db),
):
    """
    Direct POST /predict endpoint returning:
    { success, predicted_class, confidence, class_probabilities: {...}, ... }
    """
    raw_bytes, filename = await validate_and_read_image(file)
    validate_semiconductor_domain_bytes(raw_bytes, filename)
    res = await run_in_threadpool(
        run_wafer_inference,
        db=db,
        raw_bytes=raw_bytes,
        filename=filename,
        wafer_id=wafer_id,
        lot_id=lot_id,
        fab_line=fab_line,
        process_step=process_step,
        notes=notes,
        confidence_threshold=confidence_threshold,
    )
    probs_dict = {item.category: round(float(item.probability), 6) for item in res.class_probabilities}
    return {
        "success": True,
        "inspection_id": res.inspection_id,
        "wafer_id": res.wafer_id,
        "predicted_class": res.predicted_class,
        "confidence": round(float(res.confidence), 6),
        "class_probabilities": probs_dict,
        "severity": res.severity,
        "status": res.status,
        "inference_time": res.inference_time,
        "model_architecture": res.model_architecture,
        "model_version": res.model_version,
        "image_url": res.image_url,
        "heatmap_url": res.heatmap_url,
        "gradcam_overlay_url": res.gradcam_overlay_url,
        "timestamp": res.timestamp,
    }


@app.post("/api/patchcore/predict", response_model=AnomalyPredictResponse)
async def predict_patchcore_compat(
    file: UploadFile = File(...),
    wafer_id: str = Form("WFR-300-0001A"),
    lot_id: str = Form("LOT-DEFAULT"),
    fab_line: str = Form("FAB-01 / Bay C"),
    process_step: str = Form("ETCH-POLY-04"),
    notes: Optional[str] = Form(None),
    anomaly_threshold: Optional[float] = Form(None),
    db: Session = Depends(get_db),
):
    """Standalone PatchCore inference endpoint (delegates to run_anomaly_inference)."""
    raw_bytes, filename = await validate_and_read_image(file)
    validate_semiconductor_domain_bytes(raw_bytes, filename)
    checked_thr = validate_optional_threshold(anomaly_threshold, "anomaly_threshold")
    return await run_in_threadpool(
        run_anomaly_inference,
        db=db,
        raw_bytes=raw_bytes,
        filename=filename,
        wafer_id=wafer_id,
        lot_id=lot_id,
        fab_line=fab_line,
        process_step=process_step,
        notes=notes,
        anomaly_threshold=checked_thr,
    )


@app.post("/api/predict", response_model=CompleteInspectionResponse)
async def predict_combined_compat(
    file: UploadFile = File(...),
    wafer_id: str = Form("WFR-300-0001A"),
    lot_id: str = Form("LOT-DEFAULT"),
    fab_line: str = Form("FAB-01 / Bay C"),
    process_step: str = Form("ETCH-POLY-04"),
    notes: Optional[str] = Form(None),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    anomaly_threshold: Optional[float] = Form(None),
    db: Session = Depends(get_db),
):
    """Combined ResNet + PatchCore inference endpoint returning each model independently."""
    raw_bytes, filename = await validate_and_read_image(file)
    validate_semiconductor_domain_bytes(raw_bytes, filename)
    checked_cls_thr = validate_optional_threshold(confidence_threshold, "confidence_threshold")
    checked_anom_thr = validate_optional_threshold(anomaly_threshold, "anomaly_threshold")
    return await run_in_threadpool(
        run_complete_inspection,
        db=db,
        raw_bytes=raw_bytes,
        filename=filename,
        wafer_id=wafer_id,
        lot_id=lot_id,
        fab_line=fab_line,
        process_step=process_step,
        notes=notes,
        confidence_threshold=checked_cls_thr if checked_cls_thr is not None else DEFAULT_CONFIDENCE_THRESHOLD,
        anomaly_threshold=checked_anom_thr,
    )


@app.get("/")
def root():
    return {
        "service": "WaferAI Multi-Model Backend",
        "version": "2.0.0",
        "model_loaded": classifier_manager.is_loaded,
        "architecture": classifier_manager.architecture,
        "docs": "/docs",
        "predict": "/predict",
        "health": "/api/v1/health",
    }
