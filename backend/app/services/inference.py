import json
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.config import (
    CLASS_SEVERITY_MAP,
    DEFAULT_ANOMALY_THRESHOLD,
    DEFAULT_CONFIDENCE_THRESHOLD,
)
from app.database.models import InspectionRecordORM
from app.models.anomaly import anomaly_manager
from app.models.classifier import classifier_manager
from app.models.gradcam import GradCAMGenerator
from app.schemas.prediction import (
    AnomalyDetectionSummarySchema,
    AnomalyPredictResponse,
    ClassProbabilitySchema,
    ClassificationSummarySchema,
    CompleteInspectionResponse,
    InspectionSummarySchema,
    PredictionResponse,
    SuspiciousRegionSchema,
)
from app.services.image_processing import save_inspection_visuals
from app.services.localization import localize_suspicious_regions, save_anomaly_visuals
from app.services.preprocessing import (
    detect_input_domain,
    preprocess_for_anomalib_bytes,
    preprocess_wafer_bytes,
)
from app.utils.file_validation import validate_semiconductor_domain_bytes


def compute_inspection_status(
    predicted_class: str,
    confidence: float,
    severity: str,
    confidence_threshold: float,
) -> str:
    if predicted_class in ("Normal", "None") and confidence >= confidence_threshold:
        return "Passed"
    if severity in ("Critical", "High") and confidence >= confidence_threshold:
        return "Failed"
    return "Review Required"


def resolve_unified_verdict(
    cls_available: bool,
    predicted_class: Optional[str],
    cls_confidence: Optional[float],
    cls_threshold: float,
    anom_available: bool,
    anomaly_score: Optional[float],
    anom_threshold: Optional[float],
    anomaly_detected: Optional[bool] = None,
) -> Tuple[str, str]:
    """
    Calibrated multi-model aggregation keeping classifier confidence and PatchCore anomaly
    score completely independent.
    Returns (unified_status, rationale).
    Possible unified_status values:
      - Normal
      - Known Defect Detected
      - Potential Unknown Anomaly
      - Requires Manual Review
    """
    cls_confident = (
        cls_available
        and predicted_class is not None
        and cls_confidence is not None
        and cls_confidence >= cls_threshold
    )
    cls_known_defect = cls_confident and predicted_class not in ("Normal", "None")
    cls_confident_normal = cls_confident and predicted_class in ("Normal", "None")
    is_anomalous = (
        anom_available
        and anomaly_detected is True
    )
    anom_uncalibrated = anom_available and anomaly_detected is None
    thr_display = f"{anom_threshold:.3f}" if anom_threshold is not None else "uncalibrated"

    if cls_known_defect:
        if is_anomalous:
            return (
                "Known Defect Detected",
                f"Classifier identified '{predicted_class}' ({cls_confidence:.1%}) and PatchCore corroborated anomaly (score {anomaly_score:.3f} >= {thr_display}).",
            )
        return (
            "Known Defect Detected",
            f"Classifier confidently identified known defect '{predicted_class}' ({cls_confidence:.1%} >= {cls_threshold:.0%}).",
        )

    if is_anomalous:
        if cls_confident_normal:
            return (
                "Potential Unknown Anomaly",
                f"PatchCore flagged structural anomaly (score {anomaly_score:.3f} >= {thr_display}) despite nominal classification — inspect for novel/unseen defect.",
            )
        return (
            "Potential Unknown Anomaly",
            f"PatchCore detected spatial anomaly (score {anomaly_score:.3f} >= {thr_display}) not confidently matched to the 9 known defect categories.",
        )

    if anom_uncalibrated:
        return (
            "Requires Manual Review",
            f"PatchCore produced raw anomaly score {anomaly_score:.3f}, but no validation-calibrated threshold is stored in the checkpoint.",
        )

    if cls_confident_normal and (not anom_available or anomaly_detected is False):
        if anom_available:
            return (
                "Normal",
                f"Both classifier ({cls_confidence:.1%} {predicted_class}) and PatchCore (score {anomaly_score:.3f} < {thr_display}) confirm nominal wafer state.",
            )
        return (
            "Normal",
            f"Classifier confirmed {predicted_class} ({cls_confidence:.1%}); PatchCore anomaly detector not loaded.",
        )

    if not cls_available and anom_available and anomaly_detected is False:
        return (
            "Normal",
            f"PatchCore confirmed nominal pattern (score {anomaly_score:.3f} < {thr_display}); supervised classifier not loaded.",
        )

    return (
        "Requires Manual Review",
        "Prediction confidence is below the calibrated threshold or multi-model signals are borderline; operator review recommended.",
    )


def run_wafer_inference(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    wafer_id: str,
    lot_id: str = "LOT-DEFAULT",
    fab_line: str = "FAB-01 / Bay C",
    process_step: str = "ETCH-POLY-04",
    notes: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> PredictionResponse:
    if not classifier_manager.is_loaded or classifier_manager.model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Trained classification model is unavailable. "
                f"{classifier_manager.status_message}"
            ),
        )

    started = time.perf_counter()
    validate_semiconductor_domain_bytes(raw_bytes, filename)

    tensor, original_rgb, width, height = preprocess_wafer_bytes(
        raw_bytes,
        image_size=classifier_manager.input_size,
        in_channels=classifier_manager.in_channels,
    )
    domain_info = detect_input_domain(original_rgb)

    predicted_class, top_idx, confidence, prob_map = classifier_manager.predict(tensor)

    gradcam = GradCAMGenerator(
        model=classifier_manager.model,
        architecture=classifier_manager.architecture or "mobilenet_v3_large",
        device=classifier_manager.device,
    )
    overlay_rgb, heatmap_rgba = gradcam.generate(
        input_tensor=tensor,
        target_class_idx=top_idx,
        original_rgb=original_rgb,
    )

    inspection_id = f"insp-{uuid.uuid4().hex[:12]}"
    image_url, heatmap_url, gradcam_overlay_url = save_inspection_visuals(
        inspection_id=inspection_id,
        original_rgb=original_rgb,
        overlay_rgb=overlay_rgb,
        heatmap_rgba=heatmap_rgba,
    )

    elapsed_sec = round(time.perf_counter() - started, 4)
    severity = CLASS_SEVERITY_MAP.get(predicted_class, "Medium")
    status = compute_inspection_status(
        predicted_class, confidence, severity, confidence_threshold
    )

    sorted_probs = sorted(
        [ClassProbabilitySchema(category=k, probability=v) for k, v in prob_map.items()],
        key=lambda x: x.probability,
        reverse=True,
    )

    explainability_note = (
        "Grad-CAM model attention visualization highlighting spatial regions that influenced "
        "the classifier prediction (not verified physical defect segmentation)."
    )

    created_at = datetime.now(timezone.utc)
    record = InspectionRecordORM(
        id=inspection_id,
        wafer_id=wafer_id.strip() or f"WFR-{uuid.uuid4().hex[:6].upper()}",
        lot_id=lot_id,
        fab_line=fab_line,
        process_step=process_step,
        notes=notes,
        filename=filename,
        file_size=len(raw_bytes),
        image_width=width,
        image_height=height,
        predicted_class=predicted_class,
        confidence=round(confidence, 6),
        severity=severity,
        class_probabilities_json=json.dumps([p.model_dump() for p in sorted_probs]),
        inference_time=elapsed_sec,
        status=status,
        model_version=classifier_manager.model_version or "1.0.0",
        model_architecture=classifier_manager.architecture or "unknown",
        image_url=image_url,
        heatmap_url=heatmap_url,
        gradcam_overlay_url=gradcam_overlay_url,
        explainability_note=explainability_note,
        inspection_mode="classification",
        unified_status="Known Defect Detected"
        if (predicted_class not in ("Normal", "None") and confidence >= confidence_threshold)
        else (
            "Normal"
            if predicted_class in ("Normal", "None") and confidence >= confidence_threshold
            else "Requires Manual Review"
        ),
        input_domain=str(domain_info["input_domain"]),
        created_at=created_at,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return PredictionResponse(
        inspection_id=record.id,
        wafer_id=record.wafer_id,
        lot_id=record.lot_id,
        fab_line=record.fab_line,
        process_step=record.process_step,
        notes=record.notes,
        filename=record.filename,
        file_size=record.file_size,
        image_width=record.image_width,
        image_height=record.image_height,
        predicted_class=record.predicted_class,
        confidence=record.confidence,
        severity=record.severity,
        class_probabilities=sorted_probs,
        inference_time=record.inference_time,
        status=record.status,
        model_version=record.model_version,
        model_architecture=record.model_architecture,
        image_url=record.image_url,
        heatmap_url=record.heatmap_url,
        gradcam_overlay_url=record.gradcam_overlay_url,
        explainability_note=record.explainability_note,
        input_domain=str(domain_info["input_domain"]),
        classifier_in_domain=bool(domain_info["classifier_in_domain"]),
        classifier_domain_note=str(domain_info["classifier_domain_note"]),
        timestamp=created_at.isoformat(),
    )


def run_anomaly_inference(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    wafer_id: str,
    lot_id: str = "LOT-DEFAULT",
    fab_line: str = "FAB-01 / Bay C",
    process_step: str = "ETCH-POLY-04",
    notes: Optional[str] = None,
    anomaly_threshold: Optional[float] = DEFAULT_ANOMALY_THRESHOLD,
) -> AnomalyPredictResponse:
    if not anomaly_manager.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "PatchCore anomaly detection model is unavailable. "
                f"{anomaly_manager.status_message}"
            ),
        )

    started = time.perf_counter()
    validate_semiconductor_domain_bytes(raw_bytes, filename)
    tensor, original_rgb, width, height = preprocess_for_anomalib_bytes(raw_bytes)
    domain_info = detect_input_domain(original_rgb)

    anom = anomaly_manager.predict(
        image_tensor_0_1=tensor,
        original_width=width,
        original_height=height,
        threshold_override=anomaly_threshold,
    )

    anom_detected = anom["anomaly_detected"]
    active_thr = anom["threshold"]
    pmap = anom["pixel_anomaly_map"]
    if bool(anom.get("pixel_calibrated")) and anomaly_manager._external_pixel_scaling:
        contour_thr = 0.50
    elif active_thr is not None and 0.0 < float(active_thr) <= 1.0 and bool(anom.get("pixel_calibrated")):
        contour_thr = max(0.45, min(0.85, float(active_thr)))
    else:
        # Uncalibrated pixel map is zeroed (no per-image min-max fabrication): emit 0 fabricated boxes
        contour_thr = 1.1

    regions_raw, overlay_rgb, heatmap_rgba = localize_suspicious_regions(
        pixel_anomaly_map=pmap,
        original_rgb=original_rgb,
        pixel_threshold=contour_thr,
    )

    inspection_id = f"anom-{uuid.uuid4().hex[:12]}"
    orig_url, hm_url, ov_url = save_anomaly_visuals(
        inspection_id=inspection_id,
        original_rgb=original_rgb,
        overlay_rgb=overlay_rgb,
        heatmap_rgba=heatmap_rgba,
    )

    elapsed_sec = round(time.perf_counter() - started, 4)
    regions_schemas = [SuspiciousRegionSchema(**r) for r in regions_raw]
    loc_note = (
        "Anomalib PatchCore spatial anomaly localization using connected-component contours over "
        "patch distances (not a supervised pixel segmentation mask)."
    )

    created_at = datetime.now(timezone.utc)
    anom_status = str(anom["anomaly_status"])
    anom_severity = str(anom["anomaly_severity"])
    anom_score = float(anom["anomaly_score"])
    raw_score = float(anom["raw_score"])
    threshold_source = str(anom["threshold_source"])
    calibration_available = bool(anom["calibration_available"])

    if anom_detected is True:
        unified_status = "Potential Unknown Anomaly"
        legacy_pred_class = "Unclassified"
        legacy_status = "Review Required"
    elif anom_detected is False:
        unified_status = "Normal"
        legacy_pred_class = "Normal"
        legacy_status = "Passed"
    else:
        unified_status = "Requires Manual Review"
        legacy_pred_class = "Uncalibrated"
        legacy_status = "Review Required"

    # PatchCore produces unnormalized k-NN patch distance, not a calibrated probability;
    # keep legacy SQLite NOT NULL column compatible with 0.0 while API returns confidence=None / unavailable.
    stored_conf = 0.0

    record = InspectionRecordORM(
        id=inspection_id,
        wafer_id=wafer_id.strip() or f"WFR-{uuid.uuid4().hex[:6].upper()}",
        lot_id=lot_id,
        fab_line=fab_line,
        process_step=process_step,
        notes=notes,
        filename=filename,
        file_size=len(raw_bytes),
        image_width=width,
        image_height=height,
        predicted_class=legacy_pred_class,
        confidence=stored_conf,
        severity=anom_severity,
        class_probabilities_json=json.dumps([]),
        inference_time=elapsed_sec,
        status=legacy_status,
        model_version=anomaly_manager.model_version or "anomalib-patchcore",
        model_architecture=anomaly_manager.architecture or "PatchCore (wide_resnet50_2)",
        image_url=orig_url,
        heatmap_url=hm_url,
        gradcam_overlay_url=ov_url,
        explainability_note=loc_note,
        inspection_mode="anomaly",
        unified_status=unified_status,
        anomaly_score=anom_score,
        anomaly_detected=(1 if anom_detected else 0) if anom_detected is not None else None,
        anomaly_threshold=float(active_thr) if active_thr is not None else None,
        anomaly_status=anom_status,
        anomaly_severity=anom_severity,
        anomaly_heatmap_url=hm_url,
        anomaly_overlay_url=ov_url,
        suspicious_regions_json=json.dumps([r.model_dump() for r in regions_schemas]),
        suspicious_regions_count=len(regions_schemas),
        anomaly_model_version=anomaly_manager.model_version,
        anomaly_architecture=anomaly_manager.architecture,
        input_domain=str(domain_info["input_domain"]),
        raw_anomaly_score=raw_score,
        calibration_available=(1 if calibration_available else 0),
        threshold_source=threshold_source,
        optical_roi_applied=(1 if domain_info["optical_roi_applied"] else 0),
        created_at=created_at,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    return AnomalyPredictResponse(
        inspection_id=record.id,
        wafer_id=record.wafer_id,
        lot_id=record.lot_id,
        fab_line=record.fab_line,
        process_step=record.process_step,
        notes=record.notes,
        filename=record.filename,
        file_size=record.file_size,
        image_width=record.image_width,
        image_height=record.image_height,
        anomaly_score=anom_score,
        raw_anomaly_score=raw_score,
        confidence=None,
        confidence_available=False,
        threshold=float(active_thr) if active_thr is not None else None,
        threshold_source=threshold_source,
        calibration_available=calibration_available,
        anomaly_detected=anom_detected,
        anomaly_status=anom_status,
        anomaly_severity=anom_severity,
        original_image_url=orig_url,
        anomaly_heatmap_url=hm_url,
        anomaly_overlay_url=ov_url,
        suspicious_regions_count=len(regions_schemas),
        suspicious_regions=regions_schemas,
        model_architecture=anomaly_manager.architecture or "PatchCore (wide_resnet50_2)",
        model_version=anomaly_manager.model_version or "anomalib-patchcore",
        backbone=anomaly_manager.backbone,
        layers=anomaly_manager.layers,
        coreset_sampling_ratio=anomaly_manager.coreset_sampling_ratio,
        num_neighbors=anomaly_manager.num_neighbors,
        processing_time=elapsed_sec,
        localization_note=loc_note,
        input_domain=str(domain_info["input_domain"]),
        anomaly_in_domain=bool(domain_info["anomaly_in_domain"]),
        anomaly_domain_note=str(domain_info["anomaly_domain_note"]),
        optical_roi_applied=bool(domain_info["optical_roi_applied"]),
        timestamp=created_at.isoformat(),
    )


def run_complete_inspection(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    wafer_id: str,
    lot_id: str = "LOT-DEFAULT",
    fab_line: str = "FAB-01 / Bay C",
    process_step: str = "ETCH-POLY-04",
    notes: Optional[str] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    anomaly_threshold: Optional[float] = DEFAULT_ANOMALY_THRESHOLD,
) -> CompleteInspectionResponse:
    cls_avail = classifier_manager.is_loaded and classifier_manager.model is not None
    anom_avail = anomaly_manager.is_loaded

    if not cls_avail and not anom_avail:
        raise HTTPException(
            status_code=503,
            detail=(
                "Neither the supervised classification model nor the PatchCore anomaly detector "
                "is loaded. Place checkpoints in backend/models/."
            ),
        )

    started = time.perf_counter()
    validate_semiconductor_domain_bytes(raw_bytes, filename)
    inspection_id = f"full-{uuid.uuid4().hex[:12]}"

    # Independent preprocessing per model without cross-interference
    predicted_class: Optional[str] = None
    cls_confidence: Optional[float] = None
    cls_severity: Optional[str] = None
    sorted_probs: List[ClassProbabilitySchema] = []
    gradcam_hm_url: Optional[str] = None
    gradcam_ov_url: Optional[str] = None
    explainability_note: Optional[str] = None
    orig_url = ""
    original_rgb = None
    width = 0
    height = 0

    if cls_avail and classifier_manager.model is not None:
        tensor_cls, original_rgb, width, height = preprocess_wafer_bytes(
            raw_bytes,
            image_size=classifier_manager.input_size,
            in_channels=classifier_manager.in_channels,
        )
        predicted_class, top_idx, cls_confidence, prob_map = classifier_manager.predict(tensor_cls)
        cls_severity = CLASS_SEVERITY_MAP.get(predicted_class, "Medium")
        sorted_probs = sorted(
            [ClassProbabilitySchema(category=k, probability=v) for k, v in prob_map.items()],
            key=lambda x: x.probability,
            reverse=True,
        )
        gradcam = GradCAMGenerator(
            model=classifier_manager.model,
            architecture=classifier_manager.architecture or "resnet18_wm811k_1ch",
            device=classifier_manager.device,
        )
        g_overlay_rgb, g_heatmap_rgba = gradcam.generate(
            input_tensor=tensor_cls,
            target_class_idx=top_idx,
            original_rgb=original_rgb,
        )
        orig_url, gradcam_hm_url, gradcam_ov_url = save_inspection_visuals(
            inspection_id=inspection_id,
            original_rgb=original_rgb,
            overlay_rgb=g_overlay_rgb,
            heatmap_rgba=g_heatmap_rgba,
        )
        explainability_note = (
            "Grad-CAM model attention visualization highlighting spatial regions influencing "
            "the ResNet classifier (not verified physical defect segmentation)."
        )

    # Model B (Anomalib PatchCore Anomaly Detection + Spatial Localization)
    anomaly_score: Optional[float] = None
    raw_anomaly_score: Optional[float] = None
    active_anom_threshold: Optional[float] = None
    threshold_source: Optional[str] = None
    calibration_available = False
    anomaly_detected: Optional[bool] = None
    anomaly_status: Optional[str] = None
    anomaly_severity: Optional[str] = None
    anom_hm_url: Optional[str] = None
    anom_ov_url: Optional[str] = None
    regions_schemas: List[SuspiciousRegionSchema] = []
    loc_note: Optional[str] = None

    if anom_avail:
        anom_tensor, rgb_for_anom, anom_w, anom_h = preprocess_for_anomalib_bytes(raw_bytes)
        if original_rgb is None:
            original_rgb, width, height = rgb_for_anom, anom_w, anom_h

        anom = anomaly_manager.predict(
            image_tensor_0_1=anom_tensor,
            original_width=width,
            original_height=height,
            threshold_override=anomaly_threshold,
        )
        active_anom_threshold = (
            float(anom["threshold"]) if anom["threshold"] is not None else None
        )
        threshold_source = str(anom["threshold_source"])
        calibration_available = bool(anom["calibration_available"])
        anomaly_detected = anom["anomaly_detected"]
        pmap = anom["pixel_anomaly_map"]
        if bool(anom.get("pixel_calibrated")) and anomaly_manager._external_pixel_scaling:
            contour_thr = 0.50
        elif active_anom_threshold is not None and 0.0 < active_anom_threshold <= 1.0 and bool(anom.get("pixel_calibrated")):
            contour_thr = max(0.45, min(0.85, active_anom_threshold))
        else:
            contour_thr = 1.1
        regions_raw, a_overlay_rgb, a_heatmap_rgba = localize_suspicious_regions(
            pixel_anomaly_map=pmap,
            original_rgb=original_rgb,
            pixel_threshold=contour_thr,
        )
        orig_from_anom, anom_hm_url, anom_ov_url = save_anomaly_visuals(
            inspection_id=inspection_id,
            original_rgb=original_rgb,
            overlay_rgb=a_overlay_rgb,
            heatmap_rgba=a_heatmap_rgba,
        )
        if not orig_url:
            orig_url = orig_from_anom
        anomaly_score = float(anom["anomaly_score"])
        raw_anomaly_score = float(anom["raw_score"])
        anomaly_status = str(anom["anomaly_status"])
        anomaly_severity = str(anom["anomaly_severity"])
        regions_schemas = [SuspiciousRegionSchema(**r) for r in regions_raw]
        loc_note = (
            "Anomalib PatchCore spatial anomaly localization using connected-component contours over "
            "patch distances (not a supervised pixel segmentation mask)."
        )

    domain_info = detect_input_domain(original_rgb) if original_rgb is not None else {
        "input_domain": "unknown",
        "classifier_in_domain": True,
        "classifier_domain_note": None,
        "anomaly_in_domain": True,
        "anomaly_domain_note": None,
        "optical_roi_applied": False,
    }

    unified_status, rationale = resolve_unified_verdict(
        cls_available=cls_avail,
        predicted_class=predicted_class,
        cls_confidence=cls_confidence,
        cls_threshold=confidence_threshold,
        anom_available=anom_avail,
        anomaly_score=anomaly_score,
        anom_threshold=active_anom_threshold,
        anomaly_detected=anomaly_detected,
    )
    if cls_avail and not bool(domain_info["classifier_in_domain"]):
        rationale = (
            f"{rationale} Domain notice: Image appears to be '{domain_info['input_domain']}' rather than "
            "a discrete WM-811K ternary wafer map, so ResNet18 classification confidence is out-of-domain."
        )

    elapsed_sec = round(time.perf_counter() - started, 4)
    created_at = datetime.now(timezone.utc)

    legacy_status = (
        "Passed"
        if unified_status == "Normal"
        else ("Failed" if unified_status == "Known Defect Detected" else "Review Required")
    )
    effective_severity = cls_severity or anomaly_severity or "Medium"
    if unified_status == "Potential Unknown Anomaly" and effective_severity == "Low":
        effective_severity = anomaly_severity or "High"

    summary_status = (
        "Anomaly Detected"
        if anomaly_detected is True
        else unified_status
    )

    record = InspectionRecordORM(
        id=inspection_id,
        wafer_id=wafer_id.strip() or f"WFR-{uuid.uuid4().hex[:6].upper()}",
        lot_id=lot_id,
        fab_line=fab_line,
        process_step=process_step,
        notes=notes,
        filename=filename,
        file_size=len(raw_bytes),
        image_width=width,
        image_height=height,
        predicted_class=predicted_class or ("Unclassified" if unified_status != "Normal" else "Normal"),
        confidence=round(cls_confidence, 6) if cls_confidence is not None else 0.0,
        severity=effective_severity,
        class_probabilities_json=json.dumps([p.model_dump() for p in sorted_probs]),
        inference_time=elapsed_sec,
        status=legacy_status,
        model_version=classifier_manager.model_version or (anomaly_manager.model_version or "1.0.0"),
        model_architecture=classifier_manager.architecture or (anomaly_manager.architecture or "Multi-Model"),
        image_url=orig_url,
        heatmap_url=gradcam_hm_url or anom_hm_url or orig_url,
        gradcam_overlay_url=gradcam_ov_url or anom_ov_url or orig_url,
        explainability_note=explainability_note or loc_note or "",
        inspection_mode="complete",
        unified_status=unified_status,
        anomaly_score=anomaly_score,
        anomaly_detected=(1 if anomaly_detected else 0) if anomaly_detected is not None else None,
        anomaly_threshold=active_anom_threshold,
        anomaly_status=anomaly_status,
        anomaly_severity=anomaly_severity,
        anomaly_heatmap_url=anom_hm_url,
        anomaly_overlay_url=anom_ov_url,
        suspicious_regions_json=json.dumps([r.model_dump() for r in regions_schemas]),
        suspicious_regions_count=len(regions_schemas),
        anomaly_model_version=anomaly_manager.model_version,
        anomaly_architecture=anomaly_manager.architecture,
        input_domain=str(domain_info["input_domain"]),
        raw_anomaly_score=raw_anomaly_score,
        calibration_available=(1 if calibration_available else 0) if anom_avail else None,
        threshold_source=threshold_source,
        optical_roi_applied=(1 if domain_info["optical_roi_applied"] else 0) if anom_avail else None,
        created_at=created_at,
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    cls_summary = ClassificationSummarySchema(
        available=cls_avail,
        predicted_class=predicted_class,
        confidence=round(cls_confidence, 6) if cls_confidence is not None else None,
        severity=cls_severity,
        class_probabilities=sorted_probs,
        model_architecture=classifier_manager.architecture,
        model_version=classifier_manager.model_version,
        gradcam_heatmap_url=gradcam_hm_url,
        gradcam_overlay_url=gradcam_ov_url,
    )
    anom_summary = AnomalyDetectionSummarySchema(
        available=anom_avail,
        anomaly_score=anomaly_score,
        raw_anomaly_score=raw_anomaly_score,
        threshold=active_anom_threshold,
        threshold_source=threshold_source,
        calibration_available=calibration_available,
        anomaly_detected=anomaly_detected,
        anomaly_status=anomaly_status,
        anomaly_severity=anomaly_severity,
        heatmap=anom_hm_url,
        overlay=anom_ov_url,
        suspicious_regions_count=len(regions_schemas),
        suspicious_regions=regions_schemas,
        model_architecture=anomaly_manager.architecture,
        model_version=anomaly_manager.model_version,
    )
    insp_summary = InspectionSummarySchema(
        status=summary_status,
        unified_status=unified_status,
        decision_rationale=rationale,
        processing_time=elapsed_sec,
    )

    probs_dict = {p.category: p.probability for p in sorted_probs}

    return CompleteInspectionResponse(
        inspection_id=record.id,
        wafer_id=record.wafer_id,
        lot_id=record.lot_id,
        fab_line=record.fab_line,
        process_step=record.process_step,
        notes=record.notes,
        filename=record.filename,
        file_size=record.file_size,
        image_width=record.image_width,
        image_height=record.image_height,
        unified_status=unified_status,
        decision_rationale=rationale,
        classification=cls_summary,
        anomaly_detection=anom_summary,
        inspection_summary=insp_summary,
        resnet_prediction=predicted_class,
        resnet_probabilities=probs_dict,
        patchcore_anomaly_score=anomaly_score,
        patchcore_anomaly_status=anomaly_status,
        anomaly_heatmap=anom_hm_url,
        anomaly_overlay=anom_ov_url,
        classification_available=cls_avail,
        predicted_class=predicted_class,
        classification_confidence=round(cls_confidence, 6) if cls_confidence is not None else None,
        classification_severity=cls_severity,
        class_probabilities=sorted_probs,
        classification_model_version=classifier_manager.model_version,
        classification_architecture=classifier_manager.architecture,
        gradcam_heatmap_url=gradcam_hm_url,
        gradcam_overlay_url=gradcam_ov_url,
        explainability_note=explainability_note,
        anomaly_available=anom_avail,
        anomaly_score=anomaly_score,
        raw_anomaly_score=raw_anomaly_score,
        anomaly_threshold=active_anom_threshold,
        threshold_source=threshold_source,
        calibration_available=calibration_available,
        anomaly_detected=anomaly_detected,
        anomaly_status=anomaly_status,
        anomaly_severity=anomaly_severity,
        anomaly_model_version=anomaly_manager.model_version,
        anomaly_architecture=anomaly_manager.architecture,
        anomaly_heatmap_url=anom_hm_url,
        anomaly_overlay_url=anom_ov_url,
        suspicious_regions_count=len(regions_schemas),
        suspicious_regions=regions_schemas,
        localization_note=loc_note,
        original_image_url=orig_url,
        input_domain=str(domain_info["input_domain"]),
        classifier_in_domain=bool(domain_info["classifier_in_domain"]),
        classifier_domain_note=domain_info.get("classifier_domain_note"),  # type: ignore[arg-type]
        anomaly_in_domain=bool(domain_info["anomaly_in_domain"]),
        anomaly_domain_note=domain_info.get("anomaly_domain_note"),  # type: ignore[arg-type]
        optical_roi_applied=bool(domain_info["optical_roi_applied"]),
        processing_time=elapsed_sec,
        timestamp=created_at.isoformat(),
    )
