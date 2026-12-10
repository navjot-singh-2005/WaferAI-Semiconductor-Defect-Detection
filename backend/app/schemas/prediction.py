from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class WaferBaseModel(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class ClassProbabilitySchema(WaferBaseModel):
    category: str
    probability: float


class SuspiciousRegionSchema(WaferBaseModel):
    id: str
    label: str
    x: float
    y: float
    width: float
    height: float
    x_px: int
    y_px: int
    width_px: int
    height_px: int
    centroid_x: float
    centroid_y: float
    area_px: int
    area_percent: float
    anomaly_score: float
    mean_score: float
    severity: str


class PredictionResponse(WaferBaseModel):
    inspection_id: str
    wafer_id: str
    lot_id: str
    fab_line: str
    process_step: str
    notes: Optional[str] = None
    filename: str
    file_size: int
    image_width: int
    image_height: int
    predicted_class: str
    confidence: Optional[float] = None
    confidence_available: bool = True
    severity: str
    class_probabilities: List[ClassProbabilitySchema]
    inference_time: float
    status: str
    model_version: str
    model_architecture: str
    image_url: str
    heatmap_url: str
    gradcam_overlay_url: str
    explainability_type: str = "gradcam_model_attention"
    explainability_note: str
    input_domain: Optional[str] = None
    classifier_in_domain: bool = True
    classifier_domain_note: Optional[str] = None
    timestamp: str


class AnomalyPredictResponse(WaferBaseModel):
    inspection_id: str
    wafer_id: str
    lot_id: str
    fab_line: str
    process_step: str
    notes: Optional[str] = None
    filename: str
    file_size: int
    image_width: int
    image_height: int
    anomaly_score: float
    raw_anomaly_score: float
    confidence: Optional[float] = None
    confidence_available: bool = False
    threshold: Optional[float] = None
    threshold_source: str = "checkpoint_calibrated"
    calibration_available: bool = False
    anomaly_detected: Optional[bool] = None
    anomaly_status: str
    anomaly_severity: str
    original_image_url: str
    anomaly_heatmap_url: str
    anomaly_overlay_url: str
    suspicious_regions_count: int
    suspicious_regions: List[SuspiciousRegionSchema]
    model_architecture: str
    model_version: str
    backbone: Optional[str] = None
    layers: List[str] = Field(default_factory=list)
    coreset_sampling_ratio: Optional[float] = None
    num_neighbors: Optional[int] = None
    processing_time: float
    localization_note: str
    input_domain: Optional[str] = None
    anomaly_in_domain: bool = True
    anomaly_domain_note: Optional[str] = None
    optical_roi_applied: bool = False
    timestamp: str


class ClassificationSummarySchema(WaferBaseModel):
    available: bool
    predicted_class: Optional[str] = None
    confidence: Optional[float] = None
    severity: Optional[str] = None
    class_probabilities: List[ClassProbabilitySchema] = Field(default_factory=list)
    model_architecture: Optional[str] = None
    model_version: Optional[str] = None
    gradcam_heatmap_url: Optional[str] = None
    gradcam_overlay_url: Optional[str] = None


class AnomalyDetectionSummarySchema(WaferBaseModel):
    available: bool
    anomaly_score: Optional[float] = None
    raw_anomaly_score: Optional[float] = None
    threshold: Optional[float] = None
    threshold_source: Optional[str] = None
    calibration_available: bool = False
    anomaly_detected: Optional[bool] = None
    anomaly_status: Optional[str] = None
    anomaly_severity: Optional[str] = None
    heatmap: Optional[str] = None
    overlay: Optional[str] = None
    suspicious_regions_count: int = 0
    suspicious_regions: List[SuspiciousRegionSchema] = Field(default_factory=list)
    model_architecture: Optional[str] = None
    model_version: Optional[str] = None


class InspectionSummarySchema(WaferBaseModel):
    status: str
    unified_status: str
    decision_rationale: str
    processing_time: float


class CompleteInspectionResponse(WaferBaseModel):
    inspection_id: str
    wafer_id: str
    lot_id: str
    fab_line: str
    process_step: str
    notes: Optional[str] = None
    filename: str
    file_size: int
    image_width: int
    image_height: int
    unified_status: str
    decision_rationale: str

    # Structured dual-model sections
    classification: Optional[ClassificationSummarySchema] = None
    anomaly_detection: Optional[AnomalyDetectionSummarySchema] = None
    inspection_summary: Optional[InspectionSummarySchema] = None

    # Explicit flat aliases matching /api/predict integration contract
    resnet_prediction: Optional[str] = None
    resnet_probabilities: Dict[str, float] = Field(default_factory=dict)
    patchcore_anomaly_score: Optional[float] = None
    patchcore_anomaly_status: Optional[str] = None
    anomaly_heatmap: Optional[str] = None
    anomaly_overlay: Optional[str] = None

    # Model A + Model C (Classification + Grad-CAM)
    classification_available: bool
    predicted_class: Optional[str] = None
    classification_confidence: Optional[float] = None
    classification_severity: Optional[str] = None
    class_probabilities: List[ClassProbabilitySchema] = Field(default_factory=list)
    classification_model_version: Optional[str] = None
    classification_architecture: Optional[str] = None
    gradcam_heatmap_url: Optional[str] = None
    gradcam_overlay_url: Optional[str] = None
    explainability_note: Optional[str] = None

    # Model B (PatchCore Anomaly Detection + Spatial Localization)
    anomaly_available: bool
    anomaly_score: Optional[float] = None
    raw_anomaly_score: Optional[float] = None
    anomaly_threshold: Optional[float] = None
    threshold_source: Optional[str] = None
    calibration_available: bool = False
    anomaly_detected: Optional[bool] = None
    anomaly_status: Optional[str] = None
    anomaly_severity: Optional[str] = None
    anomaly_model_version: Optional[str] = None
    anomaly_architecture: Optional[str] = None
    anomaly_heatmap_url: Optional[str] = None
    anomaly_overlay_url: Optional[str] = None
    suspicious_regions_count: int = 0
    suspicious_regions: List[SuspiciousRegionSchema] = Field(default_factory=list)
    localization_note: Optional[str] = None

    original_image_url: str
    input_domain: Optional[str] = None
    classifier_in_domain: bool = True
    classifier_domain_note: Optional[str] = None
    anomaly_in_domain: bool = True
    anomaly_domain_note: Optional[str] = None
    optical_roi_applied: bool = False
    processing_time: float
    timestamp: str


class BatchPredictionItem(WaferBaseModel):
    filename: str
    wafer_id: str
    success: bool
    prediction: Optional[PredictionResponse] = None
    error: Optional[str] = None


class BatchPredictionResponse(WaferBaseModel):
    total_files: int
    succeeded: int
    failed: int
    total_inference_time: float
    results: List[BatchPredictionItem]


class ModelInfoResponse(WaferBaseModel):
    model_loaded: bool
    training_status: str
    architecture: Optional[str] = None
    model_version: Optional[str] = None
    num_classes: int
    class_names: List[str]
    input_dimensions: List[int]
    device: str
    checkpoint_path: str
    message: str


class AnomalyModelInfoResponse(WaferBaseModel):
    model_loaded: bool
    training_status: str
    architecture: Optional[str] = None
    backbone: Optional[str] = None
    layers: List[str] = Field(default_factory=list)
    coreset_sampling_ratio: Optional[float] = None
    num_neighbors: Optional[int] = None
    model_version: Optional[str] = None
    input_dimensions: List[int]
    feature_grid: List[int]
    memory_bank_size: int
    embedding_dimension: Optional[int] = None
    candidate_pool_size: Optional[int] = None
    sampling_method: Optional[str] = None
    training_samples_count: int
    calibration_available: bool = False
    scores_normalized: bool = False
    calibrated_threshold: Optional[float] = None
    raw_threshold: Optional[float] = None
    trained_at: Optional[str] = None
    calibrated_at: Optional[str] = None
    calibration_dataset: Optional[str] = None
    threshold_selection_method: Optional[str] = None
    pixel_threshold_raw: Optional[float] = None
    device: str
    checkpoint_name: str
    available_artifacts: Dict[str, bool]
    message: str


class HealthResponse(WaferBaseModel):
    status: str
    backend: str = "online"
    database: str
    model_loaded: bool
    training_status: str
    anomaly_model_loaded: bool = False
    anomaly_training_status: str = "untrained"
    device: str
    model_architecture: Optional[str] = None
    model_version: Optional[str] = None
    anomaly_architecture: Optional[str] = None
    anomaly_model_version: Optional[str] = None
    message: str


class ModelMetricsResponse(WaferBaseModel):
    trained: bool
    message: str
    architecture: Optional[str] = None
    model_version: Optional[str] = None
    trained_at: Optional[str] = None
    dataset_summary: Optional[Dict[str, object]] = None
    overall_metrics: Optional[Dict[str, float]] = None
    mean_inference_time_ms: Optional[float] = None
    class_names: List[str] = Field(default_factory=list)
    confusion_matrix: Optional[List[List[int]]] = None
    per_class_metrics: Optional[List[Dict[str, object]]] = None
    training_history: Optional[List[Dict[str, float]]] = None


class AnomalyMetricsResponse(WaferBaseModel):
    evaluated: bool
    message: str
    architecture: Optional[str] = None
    model_version: Optional[str] = None
    evaluated_at: Optional[str] = None
    dataset_split: Optional[str] = None
    test_samples_total: Optional[int] = None
    normal_samples: Optional[int] = None
    anomalous_samples: Optional[int] = None
    ground_truth_masks_available: bool = False
    confusion_matrix: Optional[Dict[str, int]] = None
    metrics: Optional[Dict[str, Optional[float]]] = None
    mean_inference_time_ms: Optional[float] = None
    note: Optional[str] = None
    validation_calibration: Optional[Dict[str, object]] = None


class MonitoringSummaryResponse(WaferBaseModel):
    backend_health: str
    database_status: str
    device: str
    classification_model: Dict[str, object]
    anomaly_model: Dict[str, object]
    total_inspections: int
    average_inference_time_sec: Optional[float] = None
    anomaly_detection_count: int
    anomaly_detection_rate: float
    prediction_distribution: Dict[str, int]
    unified_status_distribution: Dict[str, int]


class HistoryRecordSchema(WaferBaseModel):
    id: str
    wafer_id: str
    lot_id: str
    fab_line: str
    process_step: str
    notes: Optional[str] = None
    filename: str
    file_size: int
    image_width: int
    image_height: int
    predicted_class: str
    confidence: Optional[float] = None
    confidence_available: bool = True
    severity: str
    class_probabilities: List[ClassProbabilitySchema]
    inference_time: float
    status: str
    model_version: str
    model_architecture: str
    image_url: str
    heatmap_url: str
    gradcam_overlay_url: str
    explainability_note: str
    inspection_mode: str = "classification"
    unified_status: Optional[str] = None
    anomaly_score: Optional[float] = None
    anomaly_detected: Optional[bool] = None
    anomaly_threshold: Optional[float] = None
    anomaly_status: Optional[str] = None
    anomaly_severity: Optional[str] = None
    anomaly_heatmap_url: Optional[str] = None
    anomaly_overlay_url: Optional[str] = None
    suspicious_regions_count: int = 0
    suspicious_regions: List[SuspiciousRegionSchema] = Field(default_factory=list)
    anomaly_model_version: Optional[str] = None
    anomaly_architecture: Optional[str] = None
    input_domain: Optional[str] = None
    raw_anomaly_score: Optional[float] = None
    calibration_available: Optional[bool] = None
    threshold_source: Optional[str] = None
    optical_roi_applied: Optional[bool] = None
    timestamp: str


class HistoryListResponse(WaferBaseModel):
    total: int
    records: List[HistoryRecordSchema]
