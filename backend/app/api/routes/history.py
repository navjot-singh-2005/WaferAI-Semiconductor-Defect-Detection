import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.models import InspectionRecordORM
from app.schemas.prediction import (
    ClassProbabilitySchema,
    HistoryListResponse,
    HistoryRecordSchema,
    SuspiciousRegionSchema,
)
from app.services.image_processing import delete_inspection_visuals

router = APIRouter(tags=["History"])


def _to_schema(row: InspectionRecordORM) -> HistoryRecordSchema:
    try:
        probs_raw = json.loads(row.class_probabilities_json)
        probs = [ClassProbabilitySchema(**p) for p in probs_raw]
    except Exception:
        probs = []

    try:
        regions_raw = json.loads(row.suspicious_regions_json) if row.suspicious_regions_json else []
        regions = [SuspiciousRegionSchema(**r) for r in regions_raw]
    except Exception:
        regions = []

    mode = row.inspection_mode or "classification"
    has_cls_conf = (
        mode in ("classification", "complete")
        and row.confidence is not None
        and not (mode == "complete" and row.confidence == 0.0 and len(probs) == 0)
    )

    return HistoryRecordSchema(
        id=row.id,
        wafer_id=row.wafer_id,
        lot_id=row.lot_id,
        fab_line=row.fab_line,
        process_step=row.process_step,
        notes=row.notes,
        filename=row.filename,
        file_size=row.file_size,
        image_width=row.image_width,
        image_height=row.image_height,
        predicted_class=row.predicted_class,
        confidence=(row.confidence if has_cls_conf else None),
        confidence_available=has_cls_conf,
        severity=row.severity,
        class_probabilities=probs,
        inference_time=row.inference_time,
        status=row.status,
        model_version=row.model_version,
        model_architecture=row.model_architecture,
        image_url=row.image_url,
        heatmap_url=row.heatmap_url,
        gradcam_overlay_url=row.gradcam_overlay_url,
        explainability_note=row.explainability_note,
        inspection_mode=row.inspection_mode or "classification",
        unified_status=row.unified_status,
        anomaly_score=row.anomaly_score,
        anomaly_detected=(bool(row.anomaly_detected) if row.anomaly_detected is not None else None),
        anomaly_threshold=row.anomaly_threshold,
        anomaly_status=row.anomaly_status,
        anomaly_severity=row.anomaly_severity,
        anomaly_heatmap_url=row.anomaly_heatmap_url,
        anomaly_overlay_url=row.anomaly_overlay_url,
        suspicious_regions_count=row.suspicious_regions_count or 0,
        suspicious_regions=regions,
        anomaly_model_version=row.anomaly_model_version,
        anomaly_architecture=row.anomaly_architecture,
        input_domain=row.input_domain,
        raw_anomaly_score=row.raw_anomaly_score,
        calibration_available=(bool(row.calibration_available) if row.calibration_available is not None else None),
        threshold_source=row.threshold_source,
        optical_roi_applied=(bool(row.optical_roi_applied) if row.optical_roi_applied is not None else None),
        timestamp=row.created_at.isoformat(),
    )


@router.get("/history", response_model=HistoryListResponse)
def get_inspection_history(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    predicted_class: Optional[str] = Query(None),
    wafer_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    query = db.query(InspectionRecordORM)
    if predicted_class:
        query = query.filter(InspectionRecordORM.predicted_class == predicted_class)
    if wafer_id:
        query = query.filter(InspectionRecordORM.wafer_id.ilike(f"%{wafer_id}%"))

    total = query.count()
    rows = (
        query.order_by(desc(InspectionRecordORM.created_at))
        .offset(offset)
        .limit(limit)
        .all()
    )
    return HistoryListResponse(total=total, records=[_to_schema(r) for r in rows])


@router.delete("/history/{inspection_id}")
def delete_inspection_record(inspection_id: str, db: Session = Depends(get_db)):
    row = db.query(InspectionRecordORM).filter(InspectionRecordORM.id == inspection_id).first()
    if not row:
        raise HTTPException(status_code=404, detail=f"Inspection '{inspection_id}' not found.")
    db.delete(row)
    db.commit()
    delete_inspection_visuals(inspection_id)
    return {"deleted": True, "inspection_id": inspection_id}


@router.delete("/history")
def clear_inspection_history(db: Session = Depends(get_db)):
    rows = db.query(InspectionRecordORM).all()
    for row in rows:
        delete_inspection_visuals(row.id)
    deleted_count = db.query(InspectionRecordORM).delete()
    db.commit()
    return {"deleted": True, "count": deleted_count}
