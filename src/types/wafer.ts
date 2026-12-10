export type DefectCategory =
  | 'Center'
  | 'Donut'
  | 'Edge-Loc'
  | 'Edge-Ring'
  | 'Loc'
  | 'Near-Full'
  | 'Random'
  | 'Scratch'
  | 'None'
  | 'Normal'
  | 'Unclassified'
  | 'Uncalibrated';

export type DefectSeverity = 'Low' | 'Medium' | 'High' | 'Critical';

export type InspectionStatus = 'Passed' | 'Review Required' | 'Failed' | 'Cancelled';

export type UnifiedInspectionStatus =
  | 'Normal'
  | 'Known Defect Detected'
  | 'Potential Unknown Anomaly'
  | 'Requires Manual Review';

export type BackendConnectionState = 'connected' | 'untrained' | 'disconnected' | 'checking';

export interface DefectRegion {
  id: string;
  /** Normalized coordinates 0..1 relative to image dimensions */
  x: number;
  y: number;
  width: number;
  height: number;
  x_px?: number;
  y_px?: number;
  width_px?: number;
  height_px?: number;
  centroid_x?: number;
  centroid_y?: number;
  area_px?: number;
  area_percent?: number;
  anomaly_score?: number;
  mean_score?: number;
  label: string;
  confidence: number;
  severity: DefectSeverity;
  isIllustrative?: boolean;
}

export interface ClassProbability {
  category: DefectCategory | string;
  probability: number;
}

export interface BackendPredictResponse {
  inspection_id: string;
  wafer_id: string;
  lot_id: string;
  fab_line: string;
  process_step: string;
  notes?: string | null;
  filename: string;
  file_size: number;
  image_width: number;
  image_height: number;
  predicted_class: DefectCategory;
  confidence: number;
  severity: DefectSeverity;
  class_probabilities: ClassProbability[];
  inference_time: number;
  status: InspectionStatus;
  model_version: string;
  model_architecture: string;
  image_url: string;
  heatmap_url: string;
  gradcam_overlay_url: string;
  explainability_type: string;
  explainability_note: string;
  input_domain?: string | null;
  classifier_in_domain?: boolean;
  classifier_domain_note?: string | null;
  timestamp: string;
}

export interface SuspiciousRegionApi {
  id: string;
  label: string;
  x: number;
  y: number;
  width: number;
  height: number;
  x_px: number;
  y_px: number;
  width_px: number;
  height_px: number;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  area_percent: number;
  anomaly_score: number;
  mean_score: number;
  severity: DefectSeverity;
}

export interface AnomalyPredictResponse {
  inspection_id: string;
  wafer_id: string;
  lot_id: string;
  fab_line: string;
  process_step: string;
  notes?: string | null;
  filename: string;
  file_size: number;
  image_width: number;
  image_height: number;
  anomaly_score: number;
  raw_anomaly_score: number;
  confidence?: number | null;
  confidence_available?: boolean;
  threshold?: number | null;
  threshold_source?: string;
  calibration_available?: boolean;
  anomaly_detected?: boolean | null;
  anomaly_status: string;
  anomaly_severity: DefectSeverity;
  original_image_url: string;
  anomaly_heatmap_url: string;
  anomaly_overlay_url: string;
  suspicious_regions_count: number;
  suspicious_regions: SuspiciousRegionApi[];
  model_architecture: string;
  model_version: string;
  backbone?: string | null;
  layers?: string[];
  coreset_sampling_ratio?: number | null;
  num_neighbors?: number | null;
  processing_time: number;
  localization_note: string;
  input_domain?: string | null;
  anomaly_in_domain?: boolean;
  anomaly_domain_note?: string | null;
  optical_roi_applied?: boolean;
  timestamp: string;
}

export interface CompleteInspectionResponse {
  inspection_id: string;
  wafer_id: string;
  lot_id: string;
  fab_line: string;
  process_step: string;
  notes?: string | null;
  filename: string;
  file_size: number;
  image_width: number;
  image_height: number;
  unified_status: UnifiedInspectionStatus;
  decision_rationale: string;
  classification?: {
    available: boolean;
    predicted_class?: DefectCategory | null;
    confidence?: number | null;
    severity?: DefectSeverity | null;
    class_probabilities: ClassProbability[];
    model_architecture?: string | null;
    model_version?: string | null;
    gradcam_heatmap_url?: string | null;
    gradcam_overlay_url?: string | null;
  } | null;
  anomaly_detection?: {
    available: boolean;
    anomaly_score?: number | null;
    raw_anomaly_score?: number | null;
    threshold?: number | null;
    threshold_source?: string | null;
    calibration_available?: boolean;
    anomaly_detected?: boolean | null;
    anomaly_status?: string | null;
    anomaly_severity?: DefectSeverity | null;
    heatmap?: string | null;
    overlay?: string | null;
    suspicious_regions_count: number;
    suspicious_regions: SuspiciousRegionApi[];
    model_architecture?: string | null;
    model_version?: string | null;
  } | null;
  inspection_summary?: {
    status: string;
    unified_status: UnifiedInspectionStatus;
    decision_rationale: string;
    processing_time: number;
  } | null;
  classification_available: boolean;
  predicted_class?: DefectCategory | null;
  classification_confidence?: number | null;
  classification_severity?: DefectSeverity | null;
  class_probabilities: ClassProbability[];
  classification_model_version?: string | null;
  classification_architecture?: string | null;
  gradcam_heatmap_url?: string | null;
  gradcam_overlay_url?: string | null;
  explainability_note?: string | null;
  anomaly_available: boolean;
  anomaly_score?: number | null;
  raw_anomaly_score?: number | null;
  anomaly_threshold?: number | null;
  threshold_source?: string | null;
  calibration_available?: boolean;
  anomaly_detected?: boolean | null;
  anomaly_status?: string | null;
  anomaly_severity?: DefectSeverity | null;
  anomaly_model_version?: string | null;
  anomaly_architecture?: string | null;
  anomaly_heatmap_url?: string | null;
  anomaly_overlay_url?: string | null;
  suspicious_regions_count: number;
  suspicious_regions: SuspiciousRegionApi[];
  localization_note?: string | null;
  original_image_url: string;
  input_domain?: string | null;
  classifier_in_domain?: boolean;
  classifier_domain_note?: string | null;
  anomaly_in_domain?: boolean;
  anomaly_domain_note?: string | null;
  optical_roi_applied?: boolean;
  processing_time: number;
  timestamp: string;
}

export interface BatchPredictionItem {
  filename: string;
  wafer_id: string;
  success: boolean;
  prediction?: BackendPredictResponse | null;
  error?: string | null;
}

export interface BatchPredictionResponse {
  total_files: number;
  succeeded: number;
  failed: number;
  total_inference_time: number;
  results: BatchPredictionItem[];
}

export interface HealthApiResponse {
  status: string;
  backend: string;
  database: string;
  model_loaded: boolean;
  training_status: string;
  anomaly_model_loaded: boolean;
  anomaly_training_status: string;
  device: string;
  model_architecture?: string | null;
  model_version?: string | null;
  anomaly_architecture?: string | null;
  anomaly_model_version?: string | null;
  message: string;
}

export interface ModelInfoApiResponse {
  model_loaded: boolean;
  training_status: string;
  architecture?: string | null;
  model_version?: string | null;
  num_classes: number;
  class_names: string[];
  input_dimensions: number[];
  device: string;
  checkpoint_path: string;
  message: string;
}

export interface AnomalyModelInfoApiResponse {
  model_loaded: boolean;
  training_status: string;
  architecture?: string | null;
  backbone?: string | null;
  layers?: string[];
  coreset_sampling_ratio?: number | null;
  num_neighbors?: number | null;
  model_version?: string | null;
  input_dimensions: number[];
  feature_grid: number[];
  memory_bank_size: number;
  embedding_dimension?: number | null;
  candidate_pool_size?: number | null;
  sampling_method?: string | null;
  training_samples_count: number;
  calibration_available?: boolean;
  scores_normalized?: boolean;
  calibrated_threshold?: number | null;
  raw_threshold?: number | null;
  trained_at?: string | null;
  calibrated_at?: string | null;
  calibration_dataset?: string | null;
  threshold_selection_method?: string | null;
  pixel_threshold_raw?: number | null;
  device: string;
  checkpoint_name?: string;
  checkpoint_path?: string;
  available_artifacts: Record<string, boolean>;
  message: string;
}

export interface MonitoringSummaryApiResponse {
  backend_health: string;
  database_status: string;
  device: string;
  classification_model: {
    loaded: boolean;
    status: string;
    architecture?: string | null;
    version?: string | null;
    message: string;
  };
  anomaly_model: {
    loaded: boolean;
    status: string;
    architecture?: string | null;
    version?: string | null;
    memory_bank_size?: number;
    message: string;
  };
  total_inspections: number;
  average_inference_time_sec?: number | null;
  anomaly_detection_count: number;
  anomaly_detection_rate: number;
  prediction_distribution: Record<string, number>;
  unified_status_distribution: Record<string, number>;
}

export interface InspectionRecord {
  id: string;
  waferId: string;
  lotId: string;
  fabLine: string;
  processStep: string;
  notes?: string;
  fileName: string;
  fileSize: number;
  fileType: string;
  imageWidth: number;
  imageHeight: number;
  imageDataUrl: string;
  thumbnailDataUrl: string;
  heatmapUrl?: string;
  gradcamOverlayUrl?: string;
  anomalyHeatmapUrl?: string;
  anomalyOverlayUrl?: string;
  predictedClass: DefectCategory;
  confidence: number | null;
  confidenceAvailable?: boolean;
  severity: DefectSeverity;
  anomalyScore: number;
  rawAnomalyScore?: number;
  anomalyThreshold?: number | null;
  thresholdSource?: string;
  calibrationAvailable?: boolean;
  anomalyDetected?: boolean | null;
  anomalyStatus?: string;
  anomalySeverity?: DefectSeverity;
  unifiedStatus?: UnifiedInspectionStatus;
  decisionRationale?: string;
  defectRegionsCount: number;
  regions: DefectRegion[];
  classProbabilities: ClassProbability[];
  processingTime: number;
  status: InspectionStatus;
  timestamp: string;
  mode: 'live' | 'demo';
  inspectionMode?: 'classification' | 'anomaly' | 'complete';
  classificationAvailable?: boolean;
  classificationSeverity?: DefectSeverity;
  modelArchitecture?: string;
  modelVersion?: string;
  anomalyArchitecture?: string;
  anomalyModelVersion?: string;
  explainabilityNote?: string;
  localizationNote?: string;
  inputDomain?: string | null;
  classifierInDomain?: boolean;
  classifierDomainNote?: string | null;
  anomalyInDomain?: boolean;
  anomalyDomainNote?: string | null;
  opticalRoiApplied?: boolean;
}

export interface DefectCategoryInfo {
  id: Exclude<DefectCategory, 'Unclassified' | 'Normal' | 'Uncalibrated'>;
  name: string;
  shortCode: string;
  description: string;
  typicalRootCause: string;
  defaultSeverity: DefectSeverity;
  recommendedAction: string;
  color: string;
  demoSharePercent: number;
  demoCount: number;
  avgConfidence: number;
}

export interface AppSettings {
  userName: string;
  userRole: string;
  userEmail: string;
  fabFacility: string;
  confidenceThreshold: number;
  anomalyThreshold: number;
  selectedModel: 'mobilenet_v3_large' | 'efficientnet_b0' | 'resnet50';
  apiBaseUrl: string;
  preferDemoFallback: boolean;
  autoSaveHistory: boolean;
}

export interface ToastItem {
  id: string;
  title: string;
  description?: string;
  variant: 'info' | 'success' | 'warning' | 'error';
}
