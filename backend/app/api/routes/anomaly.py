import json
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.config import (
    ANOMALY_CALIBRATION_PATH,
    ANOMALY_CHECKPOINT_PATH,
    ANOMALY_INFO_PATH,
    ANOMALY_METRICS_PATH,
    DEFAULT_ANOMALY_THRESHOLD,
    DEFAULT_CONFIDENCE_THRESHOLD,
    safe_artifact_label,
)
from app.database.connection import get_db
from app.models.anomaly import anomaly_manager
from app.schemas.prediction import (
    AnomalyMetricsResponse,
    AnomalyModelInfoResponse,
    AnomalyPredictResponse,
    CompleteInspectionResponse,
)
from app.services.inference import run_anomaly_inference, run_complete_inspection
from app.utils.file_validation import (
    validate_and_read_image,
    validate_optional_threshold,
    validate_semiconductor_domain_bytes,
)

router = APIRouter(tags=["Anomaly & Complete Inspection"])


@router.post("/anomaly/predict", response_model=AnomalyPredictResponse)
async def predict_anomaly(
    file: UploadFile = File(...),
    wafer_id: str = Form("WFR-300-0001A"),
    lot_id: str = Form("LOT-DEFAULT"),
    fab_line: str = Form("FAB-01 / Bay C"),
    process_step: str = Form("ETCH-POLY-04"),
    notes: Optional[str] = Form(None),
    anomaly_threshold: Optional[float] = Form(DEFAULT_ANOMALY_THRESHOLD),
    db: Session = Depends(get_db),
):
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


@router.post("/inspection/complete", response_model=CompleteInspectionResponse)
async def complete_inspection(
    file: UploadFile = File(...),
    wafer_id: str = Form("WFR-300-0001A"),
    lot_id: str = Form("LOT-DEFAULT"),
    fab_line: str = Form("FAB-01 / Bay C"),
    process_step: str = Form("ETCH-POLY-04"),
    notes: Optional[str] = Form(None),
    confidence_threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
    anomaly_threshold: Optional[float] = Form(DEFAULT_ANOMALY_THRESHOLD),
    db: Session = Depends(get_db),
):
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


@router.get("/anomaly/model-info", response_model=AnomalyModelInfoResponse)
def get_anomaly_model_info():
    in_h, in_w = anomaly_manager.input_size
    return AnomalyModelInfoResponse(
        model_loaded=anomaly_manager.is_loaded,
        training_status=anomaly_manager.training_status,
        architecture=anomaly_manager.architecture,
        backbone=anomaly_manager.backbone,
        layers=anomaly_manager.layers,
        coreset_sampling_ratio=anomaly_manager.coreset_sampling_ratio,
        num_neighbors=anomaly_manager.num_neighbors,
        model_version=anomaly_manager.model_version,
        input_dimensions=[3, in_h, in_w],
        feature_grid=list(anomaly_manager.feature_grid),
        memory_bank_size=anomaly_manager.memory_bank_size,
        embedding_dimension=anomaly_manager.embedding_dimension,
        candidate_pool_size=anomaly_manager.candidate_pool_size,
        sampling_method=anomaly_manager.sampling_method,
        training_samples_count=anomaly_manager.training_samples_count,
        calibration_available=anomaly_manager.calibration_available,
        scores_normalized=anomaly_manager.scores_normalized,
        calibrated_threshold=(
            round(anomaly_manager.calibrated_threshold, 6)
            if anomaly_manager.calibrated_threshold is not None
            else None
        ),
        raw_threshold=(
            round(anomaly_manager.raw_threshold, 6)
            if anomaly_manager.raw_threshold is not None
            else None
        ),
        calibrated_at=anomaly_manager.calibration_metadata.get("calibrated_at"),  # type: ignore[arg-type]
        calibration_dataset=anomaly_manager.calibration_metadata.get("calibration_dataset"),  # type: ignore[arg-type]
        threshold_selection_method=anomaly_manager.calibration_metadata.get("threshold_selection_method"),  # type: ignore[arg-type]
        pixel_threshold_raw=(
            round(anomaly_manager.pixel_threshold_raw, 4)
            if anomaly_manager.pixel_threshold_raw is not None
            else None
        ),
        trained_at=anomaly_manager.trained_at,
        device=anomaly_manager.device.type,
        checkpoint_name=safe_artifact_label(anomaly_manager.checkpoint_path),
        available_artifacts={
            "checkpoint_present": anomaly_manager.checkpoint_path.exists(),
            "memory_bank": anomaly_manager.is_loaded or ANOMALY_CHECKPOINT_PATH.exists(),
            "training_info": ANOMALY_INFO_PATH.exists(),
            "evaluation_metrics": ANOMALY_METRICS_PATH.exists(),
        },
        message=anomaly_manager.status_message,
    )


@router.get("/anomaly/metrics", response_model=AnomalyMetricsResponse)
def get_anomaly_metrics():
    cal_data = None
    if ANOMALY_CALIBRATION_PATH.exists():
        try:
            cal_data = json.loads(ANOMALY_CALIBRATION_PATH.read_text(encoding="utf-8"))
        except Exception:
            cal_data = None

    if not ANOMALY_METRICS_PATH.exists():
        return AnomalyMetricsResponse(
            evaluated=False,
            message=(
                "No PatchCore evaluation metrics found. Train on normal wafers with "
                "`python training/train_anomaly.py --data-dir <path>` and evaluate on labeled test images "
                "with `python training/evaluate_anomaly.py --test-dir <path>`."
            ),
            validation_calibration=cal_data,
        )

    try:
        data = json.loads(ANOMALY_METRICS_PATH.read_text(encoding="utf-8"))
        return AnomalyMetricsResponse(
            evaluated=bool(data.get("evaluated", True)),
            message="Loaded genuine PatchCore evaluation metrics from artifacts/anomaly_metrics.json.",
            architecture=data.get("architecture"),
            model_version=data.get("model_version"),
            evaluated_at=data.get("evaluated_at"),
            dataset_split=data.get("dataset_split"),
            test_samples_total=data.get("test_samples_total"),
            normal_samples=data.get("normal_samples"),
            anomalous_samples=data.get("anomalous_samples"),
            ground_truth_masks_available=bool(data.get("ground_truth_masks_available", False)),
            confusion_matrix=data.get("confusion_matrix"),
            metrics=data.get("metrics"),
            mean_inference_time_ms=data.get("mean_inference_time_ms"),
            note=data.get("note"),
            validation_calibration=cal_data,
        )
    except Exception as exc:
        return AnomalyMetricsResponse(
            evaluated=False,
            message=f"Failed to parse anomaly_metrics.json: {exc}",
            validation_calibration=cal_data,
        )
