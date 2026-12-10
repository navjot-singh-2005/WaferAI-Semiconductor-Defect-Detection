"""
WaferAI Prediction Module (`backend/predict.py`).
Provides exact WM-811K preprocessing and torch.inference_mode() predictions
returning structured class labels, confidence, and probability distributions.
"""
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.core.config import DEFAULT_CONFIDENCE_THRESHOLD
from app.models.classifier import classifier_manager
from app.services.inference import run_wafer_inference
from app.services.preprocessing import preprocess_wafer_bytes, preprocess_wm811k_array


def predict_wafer_bytes(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    wafer_id: str = "WFR-300-0001A",
    lot_id: str = "LOT-DEFAULT",
    fab_line: str = "FAB-01 / Bay C",
    process_step: str = "ETCH-POLY-04",
    notes: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Runs validation-checked preprocessing, PyTorch inference, Grad-CAM explainability,
    and SQLite persistence, returning the structured prediction payload.
    """
    res = run_wafer_inference(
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
        "severity": res.severity,
        "status": res.status,
        "inference_time": res.inference_time,
        "class_probabilities": probs_dict,
        "class_probabilities_list": [p.model_dump() for p in res.class_probabilities],
        "model_architecture": res.model_architecture,
        "model_version": res.model_version,
        "image_url": res.image_url,
        "heatmap_url": res.heatmap_url,
        "gradcam_overlay_url": res.gradcam_overlay_url,
        "explainability_note": res.explainability_note,
        "timestamp": res.timestamp,
    }


__all__ = [
    "preprocess_wm811k_array",
    "preprocess_wafer_bytes",
    "predict_wafer_bytes",
    "classifier_manager",
]
