import {
  AnomalyModelInfoApiResponse,
  AnomalyPredictResponse,
  BackendPredictResponse,
  BatchPredictionResponse,
  CompleteInspectionResponse,
  DefectCategory,
  DefectRegion,
  DefectSeverity,
  HealthApiResponse,
  InspectionRecord,
  InspectionStatus,
  ModelInfoApiResponse,
  MonitoringSummaryApiResponse,
  SuspiciousRegionApi,
  UnifiedInspectionStatus,
} from '@/types/wafer';
import { DEFECT_CATEGORIES, isNominalWaferClass } from '@/data/waferCatalog';

export class ApiModelUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ApiModelUnavailableError';
  }
}

export class ApiConnectionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ApiConnectionError';
  }
}

export class ApiRequestError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiRequestError';
    this.status = status;
  }
}

function normalizeBaseUrl(apiBaseUrl: string): string {
  return apiBaseUrl.replace(/\/+$/, '');
}

export function resolveBackendAssetUrl(apiBaseUrl: string, path?: string | null): string | undefined {
  if (!path) return undefined;
  if (path.startsWith('http://') || path.startsWith('https://') || path.startsWith('data:')) {
    return path;
  }
  const base = normalizeBaseUrl(apiBaseUrl);
  return `${base}${path.startsWith('/') ? '' : '/'}${path}`;
}

function mapSuspiciousRegions(regions: SuspiciousRegionApi[] | undefined): DefectRegion[] {
  if (!regions) return [];
  return regions.map((r) => ({
    id: r.id,
    label: r.label,
    x: r.x,
    y: r.y,
    width: r.width,
    height: r.height,
    x_px: r.x_px,
    y_px: r.y_px,
    width_px: r.width_px,
    height_px: r.height_px,
    centroid_x: r.centroid_x,
    centroid_y: r.centroid_y,
    area_px: r.area_px,
    area_percent: r.area_percent,
    anomaly_score: r.anomaly_score,
    mean_score: r.mean_score,
    confidence: r.anomaly_score,
    severity: r.severity,
    isIllustrative: false,
  }));
}

export function mapBackendPredictionToRecord(
  apiBaseUrl: string,
  res: BackendPredictResponse
): InspectionRecord {
  const imageUrl = resolveBackendAssetUrl(apiBaseUrl, res.image_url) ?? '';
  const heatmapUrl = resolveBackendAssetUrl(apiBaseUrl, res.heatmap_url);
  const gradcamOverlayUrl = resolveBackendAssetUrl(apiBaseUrl, res.gradcam_overlay_url);
  const predictedClass = DEFECT_CATEGORIES.includes(
    res.predicted_class as Exclude<DefectCategory, 'Unclassified' | 'Normal' | 'Uncalibrated'>
  )
    ? res.predicted_class
    : isNominalWaferClass(res.predicted_class)
    ? res.predicted_class
    : 'None';

  return {
    id: res.inspection_id,
    waferId: res.wafer_id,
    lotId: res.lot_id,
    fabLine: res.fab_line,
    processStep: res.process_step,
    notes: res.notes ?? undefined,
    fileName: res.filename,
    fileSize: res.file_size,
    fileType: 'image/png',
    imageWidth: res.image_width,
    imageHeight: res.image_height,
    imageDataUrl: imageUrl,
    thumbnailDataUrl: imageUrl,
    heatmapUrl,
    gradcamOverlayUrl,
    predictedClass,
    confidence: res.confidence,
    confidenceAvailable: true,
    severity: res.severity as DefectSeverity,
    anomalyScore: Number(
      (isNominalWaferClass(res.predicted_class) ? 1 - res.confidence : res.confidence).toFixed(2)
    ),
    defectRegionsCount: 0,
    regions: [],
    classProbabilities: res.class_probabilities,
    processingTime: res.inference_time,
    status: res.status as InspectionStatus,
    timestamp: res.timestamp,
    mode: 'live',
    inspectionMode: 'classification',
    modelArchitecture: res.model_architecture,
    modelVersion: res.model_version,
    explainabilityNote: res.explainability_note,
    inputDomain: res.input_domain ?? null,
    classifierInDomain: res.classifier_in_domain ?? true,
    classifierDomainNote: res.classifier_domain_note ?? null,
  };
}

export function mapAnomalyResponseToRecord(
  apiBaseUrl: string,
  res: AnomalyPredictResponse
): InspectionRecord {
  const imageUrl = resolveBackendAssetUrl(apiBaseUrl, res.original_image_url) ?? '';
  const anomHeatmapUrl = resolveBackendAssetUrl(apiBaseUrl, res.anomaly_heatmap_url);
  const anomOverlayUrl = resolveBackendAssetUrl(apiBaseUrl, res.anomaly_overlay_url);
  const isAnom =
    res.anomaly_detected === true
      ? true
      : res.anomaly_detected === false
      ? false
      : null;

  return {
    id: res.inspection_id,
    waferId: res.wafer_id,
    lotId: res.lot_id,
    fabLine: res.fab_line,
    processStep: res.process_step,
    notes: res.notes ?? undefined,
    fileName: res.filename,
    fileSize: res.file_size,
    fileType: 'image/png',
    imageWidth: res.image_width,
    imageHeight: res.image_height,
    imageDataUrl: imageUrl,
    thumbnailDataUrl: imageUrl,
    anomalyHeatmapUrl: anomHeatmapUrl,
    anomalyOverlayUrl: anomOverlayUrl,
    predictedClass: isAnom === true ? 'Unclassified' : isAnom === false ? 'Normal' : 'Unclassified',
    confidence:
      res.confidence_available && res.confidence != null && Number.isFinite(res.confidence)
        ? res.confidence
        : null,
    confidenceAvailable: Boolean(
      res.confidence_available && res.confidence != null && Number.isFinite(res.confidence)
    ),
    severity: res.anomaly_severity,
    anomalyScore: res.anomaly_score,
    rawAnomalyScore: res.raw_anomaly_score,
    anomalyThreshold: res.threshold ?? null,
    thresholdSource: res.threshold_source,
    calibrationAvailable: res.calibration_available,
    anomalyDetected: res.anomaly_detected ?? null,
    anomalyStatus: res.anomaly_status,
    anomalySeverity: res.anomaly_severity,
    unifiedStatus:
      res.anomaly_detected === true
        ? 'Potential Unknown Anomaly'
        : res.anomaly_detected === false
        ? 'Normal'
        : 'Requires Manual Review',
    defectRegionsCount: res.suspicious_regions_count,
    regions: mapSuspiciousRegions(res.suspicious_regions),
    classProbabilities: [],
    processingTime: res.processing_time,
    status:
      res.anomaly_detected === false ? 'Passed' : 'Review Required',
    timestamp: res.timestamp,
    mode: 'live',
    inspectionMode: 'anomaly',
    anomalyArchitecture: res.model_architecture,
    anomalyModelVersion: res.model_version,
    localizationNote: res.localization_note,
    inputDomain: res.input_domain ?? null,
    anomalyInDomain: res.anomaly_in_domain ?? true,
    anomalyDomainNote: res.anomaly_domain_note ?? null,
    opticalRoiApplied: res.optical_roi_applied ?? false,
  };
}

export function mapCompleteInspectionToRecord(
  apiBaseUrl: string,
  res: CompleteInspectionResponse
): InspectionRecord {
  const imageUrl = resolveBackendAssetUrl(apiBaseUrl, res.original_image_url) ?? '';
  const gradcamHm = resolveBackendAssetUrl(
    apiBaseUrl,
    res.classification?.gradcam_heatmap_url ?? res.gradcam_heatmap_url
  );
  const gradcamOv = resolveBackendAssetUrl(
    apiBaseUrl,
    res.classification?.gradcam_overlay_url ?? res.gradcam_overlay_url
  );
  const anomHm = resolveBackendAssetUrl(
    apiBaseUrl,
    res.anomaly_detection?.heatmap ?? res.anomaly_heatmap_url
  );
  const anomOv = resolveBackendAssetUrl(
    apiBaseUrl,
    res.anomaly_detection?.overlay ?? res.anomaly_overlay_url
  );

  const legacyStatus: InspectionStatus =
    res.unified_status === 'Normal'
      ? 'Passed'
      : res.unified_status === 'Known Defect Detected'
      ? 'Failed'
      : 'Review Required';

  const clsConf = res.classification?.confidence ?? res.classification_confidence;
  const anomScore = res.anomaly_detection?.anomaly_score ?? res.anomaly_score;
  const anomDetected =
    res.anomaly_detection?.anomaly_detected !== undefined
      ? res.anomaly_detection.anomaly_detected
      : res.anomaly_detected ?? null;
  const anomThr =
    res.anomaly_detection?.threshold !== undefined
      ? res.anomaly_detection.threshold
      : res.anomaly_threshold ?? null;

  return {
    id: res.inspection_id,
    waferId: res.wafer_id,
    lotId: res.lot_id,
    fabLine: res.fab_line,
    processStep: res.process_step,
    notes: res.notes ?? undefined,
    fileName: res.filename,
    fileSize: res.file_size,
    fileType: 'image/png',
    imageWidth: res.image_width,
    imageHeight: res.image_height,
    imageDataUrl: imageUrl,
    thumbnailDataUrl: imageUrl,
    heatmapUrl: gradcamHm,
    gradcamOverlayUrl: gradcamOv,
    anomalyHeatmapUrl: anomHm,
    anomalyOverlayUrl: anomOv,
    predictedClass:
      ((res.classification?.predicted_class ?? res.predicted_class) as DefectCategory) ??
      (res.unified_status === 'Normal' ? 'Normal' : 'Unclassified'),
    confidence: clsConf != null && Number.isFinite(clsConf) ? clsConf : null,
    confidenceAvailable:
      res.classification_available !== false && clsConf != null && Number.isFinite(clsConf),
    severity: res.classification_severity ?? res.anomaly_severity ?? 'Medium',
    anomalyScore: anomScore ?? 0,
    rawAnomalyScore: res.anomaly_detection?.raw_anomaly_score ?? res.raw_anomaly_score ?? undefined,
    anomalyThreshold: anomThr,
    thresholdSource: res.anomaly_detection?.threshold_source ?? res.threshold_source ?? undefined,
    calibrationAvailable:
      res.anomaly_detection?.calibration_available ?? res.calibration_available,
    anomalyDetected: anomDetected,
    anomalyStatus: res.anomaly_detection?.anomaly_status ?? res.anomaly_status ?? undefined,
    anomalySeverity: res.anomaly_detection?.anomaly_severity ?? res.anomaly_severity ?? undefined,
    unifiedStatus: res.unified_status,
    decisionRationale: res.inspection_summary?.decision_rationale ?? res.decision_rationale,
    defectRegionsCount: res.suspicious_regions_count,
    regions: mapSuspiciousRegions(res.suspicious_regions),
    classProbabilities: res.class_probabilities,
    processingTime: res.processing_time,
    status: legacyStatus,
    timestamp: res.timestamp,
    mode: 'live',
    inspectionMode: 'complete',
    classificationAvailable: res.classification_available,
    classificationSeverity: res.classification_severity ?? undefined,
    modelArchitecture:
      res.classification?.model_architecture ?? res.classification_architecture ?? undefined,
    modelVersion: res.classification?.model_version ?? res.classification_model_version ?? undefined,
    anomalyArchitecture:
      res.anomaly_detection?.model_architecture ?? res.anomaly_architecture ?? undefined,
    anomalyModelVersion:
      res.anomaly_detection?.model_version ?? res.anomaly_model_version ?? undefined,
    explainabilityNote: res.explainability_note ?? undefined,
    localizationNote: res.localization_note ?? undefined,
    inputDomain: res.input_domain ?? null,
    classifierInDomain: res.classifier_in_domain ?? true,
    classifierDomainNote: res.classifier_domain_note ?? null,
    anomalyInDomain: res.anomaly_in_domain ?? true,
    anomalyDomainNote: res.anomaly_domain_note ?? null,
    opticalRoiApplied: res.optical_roi_applied ?? false,
  };
}

async function handleApiErrorResponse(response: Response): Promise<never> {
  let detail = `HTTP ${response.status}`;
  try {
    const errBody = (await response.json()) as {
      detail?: string | { error?: string; code?: string; message?: string };
    };
    if (typeof errBody?.detail === 'string' && errBody.detail) {
      detail = errBody.detail;
    } else if (errBody?.detail && typeof errBody.detail === 'object') {
      detail = errBody.detail.message || errBody.detail.error || detail;
    }
  } catch {
    // ignore
  }
  if (response.status === 503) {
    throw new ApiModelUnavailableError(detail);
  }
  throw new ApiRequestError(response.status, detail);
}

export async function checkBackendHealth(
  apiBaseUrl: string,
  timeoutMs = 3500
): Promise<{
  ok: boolean;
  latencyMs: number;
  health?: HealthApiResponse;
  message: string;
}> {
  const base = normalizeBaseUrl(apiBaseUrl);
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const started = performance.now();

  try {
    const res = await fetch(`${base}/api/v1/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    const latencyMs = Math.round(performance.now() - started);
    if (!res.ok) {
      return { ok: false, latencyMs, message: `HTTP ${res.status} ${res.statusText}` };
    }
    const health = (await res.json()) as HealthApiResponse;
    return { ok: true, latencyMs, health, message: health.message };
  } catch (err) {
    const latencyMs = Math.round(performance.now() - started);
    const msg =
      err instanceof Error && err.name === 'AbortError'
        ? 'Connection timed out'
        : 'FastAPI backend unreachable (offline or wrong URL)';
    return { ok: false, latencyMs, message: msg };
  } finally {
    window.clearTimeout(timer);
  }
}

export async function fetchModelInfo(apiBaseUrl: string): Promise<ModelInfoApiResponse> {
  const base = normalizeBaseUrl(apiBaseUrl);
  const res = await fetch(`${base}/api/v1/model/info`);
  if (!res.ok) throw new ApiRequestError(res.status, `Failed to fetch model info (HTTP ${res.status})`);
  return (await res.json()) as ModelInfoApiResponse;
}

export async function fetchAnomalyModelInfo(apiBaseUrl: string): Promise<AnomalyModelInfoApiResponse> {
  const base = normalizeBaseUrl(apiBaseUrl);
  const res = await fetch(`${base}/api/v1/anomaly/model-info`);
  if (!res.ok) throw new ApiRequestError(res.status, `Failed to fetch anomaly model info (HTTP ${res.status})`);
  return (await res.json()) as AnomalyModelInfoApiResponse;
}

export async function fetchMonitoringSummary(apiBaseUrl: string): Promise<MonitoringSummaryApiResponse> {
  const base = normalizeBaseUrl(apiBaseUrl);
  const res = await fetch(`${base}/api/v1/monitoring/summary`);
  if (!res.ok) throw new ApiRequestError(res.status, `Failed to fetch monitoring summary (HTTP ${res.status})`);
  return (await res.json()) as MonitoringSummaryApiResponse;
}

export async function fetchInspectionHistory(
  apiBaseUrl: string,
  limit = 200
): Promise<InspectionRecord[]> {
  const base = normalizeBaseUrl(apiBaseUrl);
  const res = await fetch(`${base}/api/v1/history?limit=${limit}`);
  if (!res.ok) throw new ApiRequestError(res.status, `Failed to load history (HTTP ${res.status})`);
  const data = (await res.json()) as {
    total: number;
    records: Array<{
      id: string;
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
      confidence: number | null;
      confidence_available?: boolean;
      severity: DefectSeverity;
      class_probabilities: Array<{ category: string; probability: number }>;
      inference_time: number;
      status: InspectionStatus;
      model_version: string;
      model_architecture: string;
      image_url: string;
      heatmap_url: string;
      gradcam_overlay_url: string;
      explainability_note: string;
      inspection_mode?: 'classification' | 'anomaly' | 'complete';
      unified_status?: UnifiedInspectionStatus | null;
      anomaly_score?: number | null;
      anomaly_detected?: boolean | null;
      anomaly_threshold?: number | null;
      anomaly_status?: string | null;
      anomaly_severity?: DefectSeverity | null;
      anomaly_heatmap_url?: string | null;
      anomaly_overlay_url?: string | null;
      suspicious_regions_count?: number;
      suspicious_regions?: SuspiciousRegionApi[];
      anomaly_model_version?: string | null;
      anomaly_architecture?: string | null;
      input_domain?: string | null;
      raw_anomaly_score?: number | null;
      calibration_available?: boolean | null;
      threshold_source?: string | null;
      optical_roi_applied?: boolean | null;
      timestamp: string;
    }>;
  };

  return data.records.map((r) => {
    const imageUrl = resolveBackendAssetUrl(base, r.image_url) ?? '';
    const mode = r.inspection_mode ?? 'classification';
    const normalizedMode: 'classification' | 'anomaly' | 'complete' =
      mode === 'anomaly' || mode === 'complete' ? mode : 'classification';
    const hasConfidence =
      r.confidence_available !== undefined
        ? Boolean(r.confidence_available && r.confidence != null && Number.isFinite(r.confidence))
        : mode === 'classification' && r.confidence != null && Number.isFinite(r.confidence);

    return {
      id: r.id,
      waferId: r.wafer_id,
      lotId: r.lot_id,
      fabLine: r.fab_line,
      processStep: r.process_step,
      notes: r.notes ?? undefined,
      fileName: r.filename,
      fileSize: r.file_size,
      fileType: 'image/png',
      imageWidth: r.image_width,
      imageHeight: r.image_height,
      imageDataUrl: imageUrl,
      thumbnailDataUrl: imageUrl,
      heatmapUrl: resolveBackendAssetUrl(base, r.heatmap_url),
      gradcamOverlayUrl: resolveBackendAssetUrl(base, r.gradcam_overlay_url),
      anomalyHeatmapUrl: resolveBackendAssetUrl(base, r.anomaly_heatmap_url),
      anomalyOverlayUrl: resolveBackendAssetUrl(base, r.anomaly_overlay_url),
      predictedClass: r.predicted_class,
      confidence: hasConfidence ? r.confidence : null,
      confidenceAvailable: hasConfidence,
      severity: r.severity,
      anomalyScore: r.anomaly_score ?? 0,
      rawAnomalyScore: r.raw_anomaly_score ?? undefined,
      anomalyDetected: r.anomaly_detected ?? null,
      anomalyThreshold: r.anomaly_threshold ?? null,
      thresholdSource: r.threshold_source ?? undefined,
      calibrationAvailable: r.calibration_available ?? undefined,
      anomalyStatus: r.anomaly_status ?? undefined,
      anomalySeverity: r.anomaly_severity ?? undefined,
      unifiedStatus: r.unified_status ?? undefined,
      defectRegionsCount: r.suspicious_regions_count ?? 0,
      regions: mapSuspiciousRegions(r.suspicious_regions),
      classProbabilities: r.class_probabilities,
      processingTime: r.inference_time,
      status: r.status,
      timestamp: r.timestamp,
      mode: 'live',
      inspectionMode: normalizedMode,
      inputDomain: r.input_domain ?? null,
      opticalRoiApplied: r.optical_roi_applied ?? false,
      modelArchitecture: r.model_architecture,
      modelVersion: r.model_version,
      anomalyArchitecture: r.anomaly_architecture ?? undefined,
      anomalyModelVersion: r.anomaly_model_version ?? undefined,
      explainabilityNote: r.explainability_note,
    };
  });
}

export async function deleteBackendHistoryRecord(
  apiBaseUrl: string,
  inspectionId: string
): Promise<void> {
  const base = normalizeBaseUrl(apiBaseUrl);
  const res = await fetch(`${base}/api/v1/history/${encodeURIComponent(inspectionId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new ApiRequestError(res.status, `Failed to delete record (HTTP ${res.status})`);
}

export async function clearBackendHistory(apiBaseUrl: string): Promise<void> {
  const base = normalizeBaseUrl(apiBaseUrl);
  const res = await fetch(`${base}/api/v1/history`, { method: 'DELETE' });
  if (!res.ok) throw new ApiRequestError(res.status, `Failed to clear history (HTTP ${res.status})`);
}

export interface PredictRequestParams {
  apiBaseUrl: string;
  file: File;
  waferId: string;
  lotId: string;
  fabLine: string;
  processStep: string;
  notes?: string;
  confidenceThreshold: number;
  anomalyThreshold?: number | null;
  signal?: AbortSignal;
}

export async function predictWaferDefect(
  params: PredictRequestParams
): Promise<InspectionRecord> {
  const base = normalizeBaseUrl(params.apiBaseUrl);
  const formData = new FormData();
  formData.append('file', params.file);
  formData.append('wafer_id', params.waferId);
  formData.append('lot_id', params.lotId);
  formData.append('fab_line', params.fabLine);
  formData.append('process_step', params.processStep);
  if (params.notes) formData.append('notes', params.notes);
  formData.append('confidence_threshold', String(params.confidenceThreshold));

  let response: Response;
  try {
    response = await fetch(`${base}/api/v1/predict`, {
      method: 'POST',
      body: formData,
      signal: params.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    throw new ApiConnectionError(`Cannot connect to FastAPI server at ${base}. Ensure uvicorn is running.`);
  }

  if (!response.ok) await handleApiErrorResponse(response);
  const payload = (await response.json()) as BackendPredictResponse;
  return mapBackendPredictionToRecord(base, payload);
}

export async function predictAnomaly(
  params: PredictRequestParams
): Promise<InspectionRecord> {
  const base = normalizeBaseUrl(params.apiBaseUrl);
  const formData = new FormData();
  formData.append('file', params.file);
  formData.append('wafer_id', params.waferId);
  formData.append('lot_id', params.lotId);
  formData.append('fab_line', params.fabLine);
  formData.append('process_step', params.processStep);
  if (params.notes) formData.append('notes', params.notes);
  if (params.anomalyThreshold !== undefined && params.anomalyThreshold !== null) {
    formData.append('anomaly_threshold', String(params.anomalyThreshold));
  }

  let response: Response;
  try {
    response = await fetch(`${base}/api/v1/anomaly/predict`, {
      method: 'POST',
      body: formData,
      signal: params.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    throw new ApiConnectionError(`Cannot connect to FastAPI server at ${base}.`);
  }

  if (!response.ok) await handleApiErrorResponse(response);
  const payload = (await response.json()) as AnomalyPredictResponse;
  return mapAnomalyResponseToRecord(base, payload);
}

export async function runCompleteInspection(
  params: PredictRequestParams
): Promise<InspectionRecord> {
  const base = normalizeBaseUrl(params.apiBaseUrl);
  const formData = new FormData();
  formData.append('file', params.file);
  formData.append('wafer_id', params.waferId);
  formData.append('lot_id', params.lotId);
  formData.append('fab_line', params.fabLine);
  formData.append('process_step', params.processStep);
  if (params.notes) formData.append('notes', params.notes);
  formData.append('confidence_threshold', String(params.confidenceThreshold));
  if (params.anomalyThreshold !== undefined && params.anomalyThreshold !== null) {
    formData.append('anomaly_threshold', String(params.anomalyThreshold));
  }

  let response: Response;
  try {
    response = await fetch(`${base}/api/v1/inspection/complete`, {
      method: 'POST',
      body: formData,
      signal: params.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    throw new ApiConnectionError(`Cannot connect to FastAPI server at ${base}.`);
  }

  if (!response.ok) await handleApiErrorResponse(response);
  const payload = (await response.json()) as CompleteInspectionResponse;
  return mapCompleteInspectionToRecord(base, payload);
}

export async function batchPredictWafers(params: {
  apiBaseUrl: string;
  files: File[];
  lotId: string;
  fabLine: string;
  processStep: string;
  confidenceThreshold: number;
  signal?: AbortSignal;
}): Promise<BatchPredictionResponse> {
  const base = normalizeBaseUrl(params.apiBaseUrl);
  const formData = new FormData();
  params.files.forEach((f) => formData.append('files', f));
  formData.append('lot_id', params.lotId);
  formData.append('fab_line', params.fabLine);
  formData.append('process_step', params.processStep);
  formData.append('confidence_threshold', String(params.confidenceThreshold));

  let response: Response;
  try {
    response = await fetch(`${base}/api/v1/batch-predict`, {
      method: 'POST',
      body: formData,
      signal: params.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') throw err;
    throw new ApiConnectionError(`Cannot connect to FastAPI server at ${base}.`);
  }

  if (!response.ok) await handleApiErrorResponse(response);
  return (await response.json()) as BatchPredictionResponse;
}
