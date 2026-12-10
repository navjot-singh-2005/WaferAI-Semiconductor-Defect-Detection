import json
from collections import Counter

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import CLASS_NAMES, METRICS_PATH, safe_artifact_label
from app.database.connection import get_db
from app.database.models import InspectionRecordORM
from app.models.anomaly import anomaly_manager
from app.models.classifier import classifier_manager
from app.schemas.prediction import (
    HealthResponse,
    ModelInfoResponse,
    ModelMetricsResponse,
    MonitoringSummaryResponse,
)

router = APIRouter(tags=["Model & Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    db_status = "connected"
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = f"error: {exc}"

    parts = []
    if classifier_manager.is_loaded:
        parts.append(f"Classifier: {classifier_manager.architecture} ready")
    else:
        parts.append("Classifier: untrained")

    if anomaly_manager.is_loaded:
        parts.append(f"Anomaly: {anomaly_manager.architecture} ready")
    else:
        parts.append("Anomaly: untrained")

    return HealthResponse(
        status="ok" if db_status == "connected" else "degraded",
        backend="online",
        database=db_status,
        model_loaded=classifier_manager.is_loaded,
        training_status=classifier_manager.training_status,
        anomaly_model_loaded=anomaly_manager.is_loaded,
        anomaly_training_status=anomaly_manager.training_status,
        device=classifier_manager.device.type,
        model_architecture=classifier_manager.architecture,
        model_version=classifier_manager.model_version,
        anomaly_architecture=anomaly_manager.architecture,
        anomaly_model_version=anomaly_manager.model_version,
        message=" | ".join(parts),
    )


@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info():
    return ModelInfoResponse(
        model_loaded=classifier_manager.is_loaded,
        training_status=classifier_manager.training_status,
        architecture=classifier_manager.architecture,
        model_version=classifier_manager.model_version,
        num_classes=len(classifier_manager.class_names),
        class_names=classifier_manager.class_names,
        input_dimensions=[
            classifier_manager.in_channels,
            classifier_manager.input_size,
            classifier_manager.input_size,
        ],
        device=classifier_manager.device.type,
        checkpoint_path=safe_artifact_label(classifier_manager.checkpoint_path),
        message=classifier_manager.status_message,
    )


@router.get("/model/metrics", response_model=ModelMetricsResponse)
def get_model_metrics():
    if not METRICS_PATH.exists():
        return ModelMetricsResponse(
            trained=False,
            message=(
                "No real evaluation metrics found. Training has not been completed yet. "
                "Run `python training/train.py --data-dir <path>` inside backend/ to generate "
                "best_model.pt and evaluation_metrics.json."
            ),
            class_names=list(CLASS_NAMES),
        )

    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return ModelMetricsResponse(
            trained=True,
            message="Loaded genuine model evaluation metrics from artifacts/evaluation_metrics.json.",
            architecture=data.get("architecture"),
            model_version=data.get("model_version"),
            trained_at=data.get("trained_at"),
            dataset_summary=data.get("dataset_summary"),
            overall_metrics=data.get("overall_metrics"),
            mean_inference_time_ms=data.get("mean_inference_time_ms"),
            class_names=data.get("class_names", list(CLASS_NAMES)),
            confusion_matrix=data.get("confusion_matrix"),
            per_class_metrics=data.get("per_class_metrics"),
            training_history=data.get("training_history"),
        )
    except Exception as exc:
        return ModelMetricsResponse(
            trained=False,
            message=f"Failed to parse evaluation_metrics.json: {exc}",
            class_names=list(CLASS_NAMES),
        )


@router.get("/monitoring/summary", response_model=MonitoringSummaryResponse)
def get_monitoring_summary(db: Session = Depends(get_db)):
    db_status = "connected"
    rows = []
    try:
        rows = db.query(InspectionRecordORM).all()
    except Exception as exc:
        db_status = f"error: {exc}"

    total = len(rows)
    avg_time = round(sum(r.inference_time for r in rows) / total, 4) if total > 0 else None

    pred_dist = Counter(r.predicted_class for r in rows)
    unified_dist = Counter(r.unified_status or r.status for r in rows)
    anom_flagged = sum(
        1
        for r in rows
        if r.anomaly_detected == 1
        or (r.anomaly_status in ("Anomaly Detected", "Critical Anomaly"))
        or r.unified_status == "Potential Unknown Anomaly"
    )
    anom_rate = round(anom_flagged / total, 4) if total > 0 else 0.0

    return MonitoringSummaryResponse(
        backend_health="online" if db_status == "connected" else "degraded",
        database_status=db_status,
        device=classifier_manager.device.type,
        classification_model={
            "loaded": classifier_manager.is_loaded,
            "status": "production_ready" if classifier_manager.is_loaded else classifier_manager.training_status,
            "architecture": classifier_manager.architecture,
            "version": classifier_manager.model_version,
            "message": classifier_manager.status_message,
        },
        anomaly_model={
            "loaded": anomaly_manager.is_loaded,
            "status": "production_ready" if anomaly_manager.is_loaded else anomaly_manager.training_status,
            "architecture": anomaly_manager.architecture,
            "version": anomaly_manager.model_version,
            "memory_bank_size": anomaly_manager.memory_bank_size,
            "message": anomaly_manager.status_message,
        },
        total_inspections=total,
        average_inference_time_sec=avg_time,
        anomaly_detection_count=anom_flagged,
        anomaly_detection_rate=anom_rate,
        prediction_distribution=dict(pred_dist),
        unified_status_distribution=dict(unified_dist),
    )
