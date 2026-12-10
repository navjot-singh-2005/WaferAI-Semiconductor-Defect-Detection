from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database.connection import Base


class InspectionRecordORM(Base):
    __tablename__ = "inspections"

    id = Column(String(64), primary_key=True, index=True)
    wafer_id = Column(String(64), nullable=False, index=True)
    lot_id = Column(String(64), nullable=False, default="LOT-DEFAULT")
    fab_line = Column(String(64), nullable=False, default="FAB-01 / Bay C")
    process_step = Column(String(64), nullable=False, default="ETCH-POLY-04")
    notes = Column(Text, nullable=True)

    filename = Column(String(255), nullable=False)
    file_size = Column(Integer, nullable=False)
    image_width = Column(Integer, nullable=False)
    image_height = Column(Integer, nullable=False)

    # Classification (Model A) & Grad-CAM (Model C)
    predicted_class = Column(String(64), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    severity = Column(String(32), nullable=False)
    class_probabilities_json = Column(Text, nullable=False)
    inference_time = Column(Float, nullable=False)
    status = Column(String(32), nullable=False)
    model_version = Column(String(64), nullable=False)
    model_architecture = Column(String(64), nullable=False)

    image_url = Column(String(512), nullable=False)
    heatmap_url = Column(String(512), nullable=False)
    gradcam_overlay_url = Column(String(512), nullable=False)
    explainability_note = Column(Text, nullable=False)

    # Multi-model & Anomaly Localization fields (backward-compatible)
    inspection_mode = Column(String(32), nullable=False, default="classification")
    unified_status = Column(String(48), nullable=True)
    anomaly_score = Column(Float, nullable=True)
    anomaly_detected = Column(Integer, nullable=True)  # 1/0 boolean or NULL if uncalibrated
    anomaly_threshold = Column(Float, nullable=True)
    anomaly_status = Column(String(32), nullable=True)
    anomaly_severity = Column(String(32), nullable=True)
    anomaly_heatmap_url = Column(String(512), nullable=True)
    anomaly_overlay_url = Column(String(512), nullable=True)
    suspicious_regions_json = Column(Text, nullable=True)
    suspicious_regions_count = Column(Integer, nullable=False, default=0)
    anomaly_model_version = Column(String(64), nullable=True)
    anomaly_architecture = Column(String(64), nullable=True)
    input_domain = Column(String(64), nullable=True)
    raw_anomaly_score = Column(Float, nullable=True)
    calibration_available = Column(Integer, nullable=True)
    threshold_source = Column(String(64), nullable=True)
    optical_roi_applied = Column(Integer, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
