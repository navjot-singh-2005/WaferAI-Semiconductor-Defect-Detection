import { useCallback, useEffect, useState } from 'react';
import { useDropzone, FileRejection } from 'react-dropzone';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Clock,
  Cpu,
  Download,
  FolderOpen,
  HardDrive,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Target,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { useWaferStore } from '@/store/useWaferStore';
import { AnomalyModelInfoApiResponse, InspectionRecord } from '@/types/wafer';
import {
  ApiConnectionError,
  ApiModelUnavailableError,
  ApiRequestError,
  fetchAnomalyModelInfo,
  predictAnomaly,
} from '@/services/api';
import { Card, CardContent, CardHeader } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge, SeverityBadge } from '@/components/ui/Badge';
import { PageHeader } from '@/components/ui/PageHeader';
import { Skeleton } from '@/components/ui/Skeleton';
import { WaferImageAnalyzer } from '@/components/inspection/WaferImageAnalyzer';
import { AnomalyScoreGauge } from '@/components/inspection/AnomalyScoreGauge';
import { cn } from '@/utils/cn';
import { formatBytes } from '@/utils/formatters';
import {
  ACCEPTED_DROPZONE_TYPES,
  MAX_IMAGE_FILE_SIZE_BYTES,
  UNSUPPORTED_IMAGE_MESSAGE,
  UNSUPPORTED_IMAGE_TITLE,
  validateImageDomainFile,
} from '@/utils/imageDomainValidator';

interface StagedImageMeta {
  file: File;
  previewUrl: string;
  width: number;
  height: number;
}

export function AnomalyDetectionPage() {
  const settings = useWaferStore((s) => s.settings);
  const backendStatus = useWaferStore((s) => s.backendStatus);
  const addInspection = useWaferStore((s) => s.addInspection);
  const pushToast = useWaferStore((s) => s.pushToast);

  const [useCalibratedThreshold, setUseCalibratedThreshold] = useState<boolean>(true);
  const [thresholdInput, setThresholdInput] = useState<string>('75.8257');
  const [waferId, setWaferId] = useState<string>('WFR-ANOM-101A');
  const [stagedImage, setStagedImage] = useState<StagedImageMeta | null>(null);

  const [modelInfo, setModelInfo] = useState<AnomalyModelInfoApiResponse | null>(null);
  const [loadingInfo, setLoadingInfo] = useState(true);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorTitle, setErrorTitle] = useState<string>('Anomaly Detection Error');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<InspectionRecord | null>(null);
  const [visualLayout, setVisualLayout] = useState<'interactive' | 'triptych'>('interactive');

  const loadTelemetry = useCallback(async () => {
    setLoadingInfo(true);
    try {
      const infoRes = await fetchAnomalyModelInfo(settings.apiBaseUrl);
      setModelInfo(infoRes);
      if (infoRes.calibrated_threshold != null) {
        setThresholdInput(infoRes.calibrated_threshold.toFixed(4));
      }
    } catch {
      setModelInfo(null);
    } finally {
      setLoadingInfo(false);
    }
  }, [settings.apiBaseUrl]);

  useEffect(() => {
    void loadTelemetry();
  }, [loadTelemetry]);

  const readImageDimensions = (dataUrl: string): Promise<{ width: number; height: number }> =>
    new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => resolve({ width: 512, height: 512 });
      img.src = dataUrl;
    });

  const onDropAccepted = useCallback(
    async (files: File[]) => {
      const file = files[0];
      if (!file) return;
      setResult(null);
      setErrorMsg(null);
      setErrorTitle('Anomaly Detection Error');

      const validation = await validateImageDomainFile(file);
      if (!validation.supported) {
        const title = validation.title ?? UNSUPPORTED_IMAGE_TITLE;
        const msg = validation.message || UNSUPPORTED_IMAGE_MESSAGE;
        setStagedImage(null);
        setResult(null);
        setErrorTitle(title);
        setErrorMsg(msg);
        pushToast({
          title,
          description: msg,
          variant: 'error',
        });
        return;
      }

      const reader = new FileReader();
      reader.onload = async () => {
        const previewUrl = String(reader.result);
        const dims = await readImageDimensions(previewUrl);
        setStagedImage({
          file,
          previewUrl,
          width: dims.width,
          height: dims.height,
        });
        pushToast({
          title: 'Test image ready',
          description: `${file.name} (${dims.width}×${dims.height}px)`,
          variant: 'info',
        });
      };
      reader.readAsDataURL(file);
    },
    [pushToast]
  );

  const onDropRejected = useCallback(
    (rejections: FileRejection[]) => {
      const firstErr = rejections[0]?.errors[0];
      const isTooLarge = firstErr?.code === 'file-too-large';
      const title = isTooLarge ? 'File Too Large' : 'Unsupported File Format';
      const msg = isTooLarge
        ? 'Image exceeds the 20 MB maximum upload limit.'
        : `Upload rejected: ${firstErr?.message ?? 'Invalid file format.'} Supported: PNG, JPG, JPEG, WEBP, BMP, TIFF.`;
      setStagedImage(null);
      setResult(null);
      setErrorTitle(title);
      setErrorMsg(msg);
      pushToast({
        title,
        description: msg,
        variant: 'error',
      });
    },
    [pushToast]
  );

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDropAccepted,
    onDropRejected,
    accept: ACCEPTED_DROPZONE_TYPES,
    maxFiles: 1,
    maxSize: MAX_IMAGE_FILE_SIZE_BYTES,
    noClick: Boolean(stagedImage),
  });

  const handleClearImage = () => {
    setStagedImage(null);
    setResult(null);
    setErrorMsg(null);
    setErrorTitle('Anomaly Detection Error');
  };

  const handleResetWorkspace = () => {
    handleClearImage();
    setWaferId('WFR-ANOM-101A');
    setUseCalibratedThreshold(true);
    if (modelInfo?.calibrated_threshold != null) {
      setThresholdInput(modelInfo.calibrated_threshold.toFixed(4));
    }
  };

  const handleRunPatchCore = async () => {
    if (!stagedImage) return;
    setErrorTitle('Anomaly Detection Error');
    setErrorMsg(null);

    const validation = await validateImageDomainFile(stagedImage.file);
    if (!validation.supported) {
      const title = validation.title ?? UNSUPPORTED_IMAGE_TITLE;
      const msg = validation.message || UNSUPPORTED_IMAGE_MESSAGE;
      setStagedImage(null);
      setResult(null);
      setErrorTitle(title);
      setErrorMsg(msg);
      pushToast({
        title,
        description: msg,
        variant: 'error',
      });
      return;
    }

    const parsedThreshold = Number(thresholdInput);
    if (!useCalibratedThreshold && (!Number.isFinite(parsedThreshold) || parsedThreshold <= 0)) {
      const msg = 'Custom threshold must be a finite positive number.';
      setErrorMsg(msg);
      pushToast({ title: 'Invalid threshold', description: msg, variant: 'error' });
      return;
    }

    setIsAnalyzing(true);
    try {
      const record = await predictAnomaly({
        apiBaseUrl: settings.apiBaseUrl,
        file: stagedImage.file,
        waferId: waferId.trim() || 'WFR-ANOM-01',
        lotId: 'LOT-ANOM-01',
        fabLine: 'FAB-01 / Bay C',
        processStep: 'INLINE-AD',
        confidenceThreshold: settings.confidenceThreshold,
        anomalyThreshold: useCalibratedThreshold ? null : parsedThreshold,
      });
      setResult(record);
      addInspection(record);
      pushToast({
        title: `Anomaly Status: ${record.anomalyStatus}`,
        description: `Score ${record.anomalyScore.toFixed(3)} · ${record.defectRegionsCount} region(s)`,
        variant: record.anomalyStatus === 'Normal' ? 'success' : 'warning',
      });
    } catch (err) {
      setResult(null);
      let msg = err instanceof Error ? err.message : 'PatchCore inference failed.';
      if (err instanceof ApiRequestError && err.status === 422) {
        setStagedImage(null);
        setErrorTitle(UNSUPPORTED_IMAGE_TITLE);
        msg = err.message || UNSUPPORTED_IMAGE_MESSAGE;
      } else if (err instanceof ApiModelUnavailableError) {
        msg = `PatchCore memory bank unavailable: ${err.message}`;
      } else if (err instanceof ApiConnectionError) {
        msg = `Backend offline: ${err.message}`;
      }
      setErrorMsg(msg);
      pushToast({
        title:
          err instanceof ApiRequestError && err.status === 422
            ? UNSUPPORTED_IMAGE_TITLE
            : 'Anomaly detection unavailable',
        description: msg,
        variant: 'error',
      });
    } finally {
      setIsAnalyzing(false);
    }
  };

  const patchcoreOperationalBadge = loadingInfo
    ? { label: 'Checking PatchCore...', variant: 'outline' as const, dot: 'bg-[#5279C7] animate-pulse' }
    : backendStatus === 'disconnected'
    ? { label: 'Backend Offline', variant: 'critical' as const, dot: 'bg-[#D46F78]' }
    : modelInfo?.model_loaded
    ? { label: 'PatchCore Ready', variant: 'secondary' as const, dot: 'bg-[#54A69A]' }
    : { label: 'Checkpoint Unavailable', variant: 'warning' as const, dot: 'bg-[#D6A45D]' };

  const numericThreshold = Number(thresholdInput);
  const activeThresholdDisplay = useCalibratedThreshold
    ? modelInfo?.calibrated_threshold != null
      ? modelInfo.calibrated_threshold.toFixed(4)
      : 'Uncalibrated'
    : Number.isFinite(numericThreshold) && numericThreshold > 0
    ? numericThreshold.toFixed(4)
    : 'Invalid';

  const sliderValue = Number.isFinite(numericThreshold)
    ? Math.min(140, Math.max(20, numericThreshold))
    : 75.8;

  const isUncalibrated = result ? result.anomalyDetected == null : false;
  const isAnomalous = result ? result.anomalyDetected === true : false;
  const isCritical = result ? result.anomalyStatus === 'Critical Anomaly' : false;
  const canRunInference =
    Boolean(stagedImage) &&
    !isAnalyzing &&
    Boolean(modelInfo?.model_loaded) &&
    backendStatus !== 'disconnected';

  return (
    <div className="space-y-6">
      {/* 1. Compact Header */}
      <PageHeader
        title="Anomaly Detection"
        description="Unsupervised semiconductor surface anomaly detection powered by PatchCore."
        badge={
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant={patchcoreOperationalBadge.variant}>
              <span className={cn('h-1.5 w-1.5 rounded-full', patchcoreOperationalBadge.dot)} />
              {patchcoreOperationalBadge.label}
            </Badge>
            {modelInfo?.backbone && (
              <Badge variant="outline">
                <Cpu className="h-3 w-3" />
                {modelInfo.backbone} · {modelInfo.input_dimensions?.slice(1).join('×') ?? '512×512'}
              </Badge>
            )}
          </div>
        }
        actions={
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => void loadTelemetry()}
              disabled={loadingInfo}
            >
              <RefreshCw className={cn('h-3.5 w-3.5', loadingInfo && 'animate-spin')} />
              Refresh Status
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={() => void handleRunPatchCore()}
              disabled={!canRunInference}
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              {isAnalyzing ? 'Running PatchCore...' : 'Run Anomaly Detection'}
            </Button>
          </div>
        }
      />

      {errorMsg && (
        <div className="flex items-start gap-3 rounded-xl border border-[#ECC5C9] bg-[#FBEFF0] px-4 py-3 text-xs text-[#7F323A]">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#D46F78]" />
          <div className="min-w-0 flex-1">
            <p className="font-semibold">{errorTitle}</p>
            <p className="mt-0.5 leading-relaxed">{errorMsg}</p>
          </div>
        </div>
      )}

      {/* 2. Balanced Top Configuration Section: 42% / 25% / 33% on Desktop */}
      <div className="grid grid-cols-1 items-stretch gap-5 lg:grid-cols-12 xl:grid-cols-[42fr_25fr_33fr]">
        {/* CARD A — IMAGE UPLOAD (42%) */}
        <Card className="flex flex-col lg:col-span-5 xl:col-span-1">
          <CardHeader
            title="Test Wafer Input"
            subtitle="PNG, JPG, JPEG, WEBP, BMP, TIFF · Max 20 MB"
            action={
              stagedImage && (
                <div className="flex items-center gap-1">
                  <Button variant="ghost" size="sm" onClick={handleResetWorkspace} title="Reset workspace">
                    <RotateCcw className="h-3.5 w-3.5" />
                    Reset
                  </Button>
                  <Button variant="ghost" size="sm" onClick={handleClearImage} title="Remove image">
                    <Trash2 className="h-3.5 w-3.5 text-[#D46F78]" />
                    Remove
                  </Button>
                </div>
              )
            }
          />
          <CardContent className="flex flex-1 flex-col justify-between space-y-4">
            <div
              {...getRootProps()}
              className={cn(
                'group flex cursor-pointer items-center gap-4 rounded-xl border-2 border-dashed p-4 transition-all',
                isDragActive
                  ? 'border-[#5279C7] bg-[#EEF3FA]'
                  : stagedImage
                  ? 'border-[#D5DCE4] bg-white'
                  : 'border-[#C5D0DE] bg-[#E9EDF2]/45 hover:border-[#5279C7] hover:bg-[#EEF3FA]/50'
              )}
            >
              <input {...getInputProps()} />
              {stagedImage ? (
                <>
                  <img
                    src={stagedImage.previewUrl}
                    alt={stagedImage.file.name}
                    className="h-20 w-20 shrink-0 rounded-lg border border-[#D5DCE4] bg-[#202B3C] object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-semibold text-[#202B3C]">
                      {stagedImage.file.name}
                    </p>
                    <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 font-mono text-xs text-[#5A6779]">
                      <span>
                        {stagedImage.width}×{stagedImage.height}px
                      </span>
                      <span>{formatBytes(stagedImage.file.size)}</span>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        open();
                      }}
                      className="mt-2 text-xs font-medium text-[#5279C7] hover:underline"
                    >
                      Replace image
                    </button>
                  </div>
                </>
              ) : (
                <>
                  <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-xl bg-[#EEF3FA] text-[#5279C7] transition-transform group-hover:scale-105">
                    <UploadCloud className="h-6 w-6" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="text-sm font-semibold text-[#202B3C]">
                      {isDragActive ? 'Drop wafer image here' : 'Drag and drop test wafer'}
                    </p>
                    <p className="mt-0.5 text-xs text-[#5A6779]">
                      Semiconductor surface or microscopy capture
                    </p>
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      className="mt-3"
                      onClick={(e) => {
                        e.stopPropagation();
                        open();
                      }}
                    >
                      <FolderOpen className="h-3.5 w-3.5" />
                      Browse Image
                    </Button>
                  </div>
                </>
              )}
            </div>

            <div>
              <label className="block text-[11px] font-medium text-[#5A6779]">Wafer ID</label>
              <input
                type="text"
                value={waferId}
                onChange={(e) => setWaferId(e.target.value)}
                className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-2.5 font-mono text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
              />
            </div>
          </CardContent>
        </Card>

        {/* CARD B — THRESHOLD CALIBRATION (25%) */}
        <Card className="flex flex-col lg:col-span-3 xl:col-span-1">
          <CardHeader
            title="Threshold Calibration"
            subtitle="Anomaly decision boundary"
            action={
              <Badge variant={modelInfo?.calibration_available ? 'secondary' : 'warning'}>
                {useCalibratedThreshold
                  ? modelInfo?.calibration_available
                    ? 'Calibrated'
                    : 'Uncalibrated'
                  : 'Custom'}
              </Badge>
            }
          />
          <CardContent className="flex flex-1 flex-col justify-between space-y-3.5">
            <div className="rounded-xl border border-[#D5DCE4] bg-white p-3">
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-[11px] font-medium text-[#5A6779]">Active Threshold</span>
                <span className="font-mono text-xl font-bold text-[#202B3C] tabular-nums">
                  {activeThresholdDisplay}
                </span>
              </div>
              <label className="mt-3 flex cursor-pointer items-center justify-between gap-2 border-t border-[#E9EDF2] pt-2.5 text-xs">
                <span className="font-medium text-[#202B3C]">Use Checkpoint Threshold</span>
                <input
                  type="checkbox"
                  checked={useCalibratedThreshold}
                  onChange={(e) => setUseCalibratedThreshold(e.target.checked)}
                  className="h-4 w-4 accent-[#5279C7]"
                />
              </label>
            </div>

            <div className={cn('space-y-2 transition-opacity', useCalibratedThreshold && 'opacity-50')}>
              <div className="flex items-center justify-between text-[11px] font-medium text-[#202B3C]">
                <span className="flex items-center gap-1.5">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-[#5279C7]" />
                  Custom Threshold
                </span>
                <span className="font-mono text-[#5A6779]">20 – 140</span>
              </div>
              <input
                type="range"
                min={20}
                max={140}
                step={0.1}
                disabled={useCalibratedThreshold}
                value={sliderValue}
                onChange={(e) => setThresholdInput(Number(e.target.value).toFixed(4))}
                className="h-1.5 w-full cursor-pointer accent-[#5279C7] disabled:cursor-not-allowed"
                aria-label="Custom threshold slider"
              />
              <input
                type="number"
                step="0.01"
                disabled={useCalibratedThreshold}
                value={thresholdInput}
                onChange={(e) => setThresholdInput(e.target.value)}
                placeholder="75.8257"
                className="h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-2.5 font-mono text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20 disabled:cursor-not-allowed"
              />
            </div>

            <details className="group rounded-lg border border-[#D5DCE4] bg-white px-3 py-2 text-[11px] text-[#5A6779]">
              <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-[#202B3C]">
                <span>Calibration Details</span>
                <ChevronDown className="h-3.5 w-3.5 transition-transform group-open:rotate-180" />
              </summary>
              <div className="mt-2 space-y-1 border-t border-[#E9EDF2] pt-2">
                <p>
                  Raw Val Threshold:{' '}
                  <strong className="font-mono text-[#202B3C]">
                    {modelInfo?.raw_threshold != null ? modelInfo.raw_threshold.toFixed(4) : '—'}
                  </strong>
                </p>
                {modelInfo?.calibration_dataset && (
                  <p className="leading-snug">{modelInfo.calibration_dataset}</p>
                )}
              </div>
            </details>
          </CardContent>
        </Card>

        {/* CARD C — PATCHCORE MODEL INFORMATION (33%) */}
        <Card className="flex flex-col lg:col-span-4 xl:col-span-1">
          <CardHeader
            title="PatchCore Artifact"
            subtitle={modelInfo?.checkpoint_name ?? 'patchcore_trained.pt'}
            action={
              <Badge variant={modelInfo?.model_loaded ? 'secondary' : 'outline'}>
                {modelInfo?.model_loaded ? 'Loaded' : loadingInfo ? 'Loading' : 'Unavailable'}
              </Badge>
            }
          />
          <CardContent className="flex flex-1 flex-col justify-between space-y-3 text-xs">
            {loadingInfo && !modelInfo ? (
              <div className="space-y-2.5">
                <Skeleton className="h-4 w-full" />
                <Skeleton className="h-4 w-5/6" />
                <Skeleton className="h-4 w-full" />
                <Skeleton className="h-4 w-4/5" />
                <Skeleton className="h-4 w-full" />
              </div>
            ) : (
              <dl className="divide-y divide-[#E9EDF2]">
                <div className="flex items-center justify-between py-2 first:pt-0">
                  <dt className="flex items-center gap-1.5 text-[#5A6779]">
                    <Cpu className="h-3.5 w-3.5 text-[#5279C7]" />
                    Backbone
                  </dt>
                  <dd className="font-mono font-semibold text-[#202B3C]">
                    {modelInfo?.backbone ?? 'wide_resnet50_2'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-2">
                  <dt className="flex items-center gap-1.5 text-[#5A6779]">
                    <Layers className="h-3.5 w-3.5 text-[#5279C7]" />
                    Feature Layers
                  </dt>
                  <dd className="font-mono font-semibold text-[#202B3C]">
                    {modelInfo?.layers?.join(' + ') ?? 'layer2 + layer3'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-2">
                  <dt className="flex items-center gap-1.5 text-[#5A6779]">
                    <Target className="h-3.5 w-3.5 text-[#54A69A]" />
                    Coreset / k-NN
                  </dt>
                  <dd className="font-mono font-semibold text-[#202B3C]">
                    ratio {modelInfo?.coreset_sampling_ratio ?? 0.1} · k={modelInfo?.num_neighbors ?? 9}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-2">
                  <dt className="flex items-center gap-1.5 text-[#5A6779]">
                    <HardDrive className="h-3.5 w-3.5 text-[#5279C7]" />
                    Memory Bank
                  </dt>
                  <dd className="font-mono font-semibold text-[#202B3C]">
                    {modelInfo?.memory_bank_size
                      ? `${modelInfo.memory_bank_size.toLocaleString()} × ${modelInfo.embedding_dimension ?? 1536}`
                      : '—'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-2">
                  <dt className="flex items-center gap-1.5 text-[#5A6779]">
                    <CheckCircle2 className="h-3.5 w-3.5 text-[#54A69A]" />
                    Normal Training Set
                  </dt>
                  <dd className="font-mono font-semibold text-[#202B3C]">
                    {modelInfo?.training_samples_count
                      ? `${modelInfo.training_samples_count.toLocaleString()} images`
                      : '—'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-2 last:pb-0">
                  <dt className="flex items-center gap-1.5 text-[#5A6779]">
                    <Activity className="h-3.5 w-3.5 text-[#5A6779]" />
                    Input / Device
                  </dt>
                  <dd className="font-mono text-[#202B3C]">
                    {modelInfo?.input_dimensions?.slice(1).join('×') ?? '512×512'} ·{' '}
                    {modelInfo?.device?.toUpperCase() ?? 'CPU'}
                  </dd>
                </div>
              </dl>
            )}

            <details className="group rounded-lg border border-[#D5DCE4] bg-white px-3 py-2 text-[11px] text-[#5A6779]">
              <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-[#202B3C]">
                <span>Sampling &amp; Artifact Metadata</span>
                <ChevronDown className="h-3.5 w-3.5 transition-transform group-open:rotate-180" />
              </summary>
              <div className="mt-2 space-y-1 border-t border-[#E9EDF2] pt-2">
                <p>
                  File:{' '}
                  <strong className="font-mono text-[#202B3C]">
                    {modelInfo?.checkpoint_name ?? 'patchcore_trained.pt'}
                  </strong>
                </p>
                {modelInfo?.candidate_pool_size != null && (
                  <p>
                    Candidate Pool:{' '}
                    <strong className="font-mono text-[#202B3C]">
                      {modelInfo.candidate_pool_size.toLocaleString()}
                    </strong>
                  </p>
                )}
                {modelInfo?.sampling_method && (
                  <p className="leading-snug">{modelInfo.sampling_method}</p>
                )}
              </div>
            </details>
          </CardContent>
        </Card>
      </div>

      {/* 3. Full-Width Anomaly Result Summary & Visualization Workspace */}
      {!stagedImage && !result ? (
        <div className="flex min-h-[460px] flex-col items-center justify-center rounded-xl border border-dashed border-[#C5D0DE] bg-[#F7F8FA] p-10 text-center shadow-card">
          <div className="flex h-24 w-24 items-center justify-center rounded-2xl bg-[#E9EDF2] text-[#303E52]">
            <svg viewBox="0 0 80 80" className="h-16 w-16" fill="none" aria-hidden="true">
              <circle cx="40" cy="40" r="28" stroke="#5279C7" strokeWidth="2" strokeDasharray="4 3" />
              <circle cx="40" cy="40" r="14" stroke="#54A69A" strokeWidth="2" fill="#EEF7F5" />
              <path d="M40 8v10M40 62v10M8 40h10M62 40h10" stroke="#303E52" strokeWidth="2" strokeLinecap="round" />
            </svg>
          </div>
          <h2 className="mt-5 text-base font-semibold text-[#202B3C]">
            PatchCore Anomaly Inspection Canvas
          </h2>
          <p className="mt-1.5 max-w-md text-xs leading-relaxed text-[#5A6779]">
            Upload a semiconductor microscopy or wafer surface image to compute anomaly scores and visualize spatial heatmaps.
          </p>
          <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
            {['PNG', 'JPG', 'JPEG', 'WEBP', 'BMP', 'TIFF', 'Max 20 MB'].map((fmt) => (
              <span
                key={fmt}
                className="rounded-full border border-[#D5DCE4] bg-white px-2.5 py-0.5 font-mono text-[11px] text-[#5A6779]"
              >
                {fmt}
              </span>
            ))}
          </div>
          <Button variant="primary" size="sm" className="mt-5" onClick={open}>
            <FolderOpen className="h-3.5 w-3.5" />
            Upload Test Wafer
          </Button>
        </div>
      ) : (
        <div className="space-y-5">
          {/* Result Summary (after inference) */}
          {result && (
            <Card
              className={cn(
                'border-l-4',
                isCritical
                  ? 'border-l-[#D46F78]'
                  : isAnomalous || isUncalibrated
                  ? 'border-l-[#D6A45D]'
                  : 'border-l-[#54A69A]'
              )}
            >
              <CardContent className="space-y-4 py-4">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-3.5">
                    <div
                      className={cn(
                        'flex h-11 w-11 shrink-0 items-center justify-center rounded-xl',
                        isCritical
                          ? 'bg-[#FBEFF0] text-[#D46F78]'
                          : isAnomalous
                          ? 'bg-[#FBF5EA] text-[#D6A45D]'
                          : 'bg-[#EEF7F5] text-[#54A69A]'
                      )}
                    >
                      {isAnomalous ? (
                        <AlertTriangle className="h-5 w-5" />
                      ) : (
                        <CheckCircle2 className="h-5 w-5" />
                      )}
                    </div>
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-xs font-semibold uppercase tracking-wider text-[#5A6779]">
                          PatchCore Verdict
                        </span>
                        <Badge
                          variant={
                            isCritical
                              ? 'critical'
                              : isAnomalous || isUncalibrated
                              ? 'warning'
                              : 'secondary'
                          }
                        >
                          {isUncalibrated ? 'UNCALIBRATED' : result.anomalyStatus}
                        </Badge>
                      </div>
                      <p className="mt-0.5 text-xs text-[#5A6779]">
                        {result.waferId} · {result.anomalyArchitecture ?? 'PatchCore'} ·{' '}
                        <span className="font-mono">{result.processingTime.toFixed(3)}s</span>
                      </p>
                    </div>
                  </div>

                  {/* Clean KPI Summary Values */}
                  <div className="flex flex-wrap items-center gap-6">
                    <div>
                      <p className="text-[11px] font-medium text-[#5A6779]">Verdict</p>
                      <p className="font-mono text-base font-bold text-[#202B3C]">
                        {result.anomalyDetected === true
                          ? 'Abnormal'
                          : result.anomalyDetected === false
                          ? 'Normal'
                          : 'Uncalibrated'}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] font-medium text-[#5A6779]">Anomaly Score</p>
                      <p
                        className={cn(
                          'font-mono text-2xl font-bold tabular-nums',
                          isCritical
                            ? 'text-[#D46F78]'
                            : isAnomalous
                            ? 'text-[#D6A45D]'
                            : 'text-[#54A69A]'
                        )}
                      >
                        {result.anomalyScore.toFixed(3)}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] font-medium text-[#5A6779]">Threshold</p>
                      <p className="font-mono text-base font-bold text-[#202B3C] tabular-nums">
                        {result.anomalyThreshold != null ? result.anomalyThreshold.toFixed(4) : 'N/A'}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] font-medium text-[#5A6779]">Localized Zones</p>
                      <p className="font-mono text-lg font-bold text-[#202B3C] tabular-nums">
                        {result.defectRegionsCount}
                      </p>
                    </div>
                    <div>
                      <p className="text-[11px] font-medium text-[#5A6779]">Runtime</p>
                      <p className="flex items-center gap-1 font-mono text-base font-bold text-[#202B3C]">
                        <Clock className="h-3.5 w-3.5 text-[#54A69A]" />
                        {result.processingTime.toFixed(3)}s
                      </p>
                    </div>
                  </div>
                </div>

                <AnomalyScoreGauge
                  score={result.anomalyScore}
                  threshold={result.anomalyThreshold}
                  anomalyDetected={result.anomalyDetected}
                />

                {(result.anomalyDomainNote || result.localizationNote) && (
                  <details className="group rounded-lg border border-[#D5DCE4] bg-white px-3.5 py-2 text-[11px] text-[#5A6779]">
                    <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-[#202B3C]">
                      <span>Inference Domain &amp; Localization Scope</span>
                      <ChevronDown className="h-3.5 w-3.5 transition-transform group-open:rotate-180" />
                    </summary>
                    <div className="mt-2 space-y-1 border-t border-[#E9EDF2] pt-2 leading-relaxed">
                      {result.inputDomain && (
                        <p>
                          Detected Domain: <strong className="font-mono text-[#202B3C]">{result.inputDomain}</strong>
                          {result.opticalRoiApplied ? ' · Circular optical wafer ROI masking active' : ''}
                        </p>
                      )}
                      {result.anomalyDomainNote && <p>{result.anomalyDomainNote}</p>}
                      {result.localizationNote && <p>{result.localizationNote}</p>}
                    </div>
                  </details>
                )}
              </CardContent>
            </Card>
          )}

          {/* Workspace Header Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] px-4 py-2.5 text-xs shadow-card">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="font-mono font-semibold text-[#202B3C]">{waferId}</span>
              {stagedImage && (
                <span className="font-mono text-[#5A6779]">
                  {stagedImage.width}×{stagedImage.height}px · {formatBytes(stagedImage.file.size)}
                </span>
              )}
              {!result && (
                <span className="text-[#5A6779]">Preview ready — click Run Anomaly Detection</span>
              )}
            </div>

            {result && (
              <div className="inline-flex rounded-lg border border-[#D5DCE4] bg-[#E9EDF2]/70 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setVisualLayout('interactive')}
                  className={cn(
                    'rounded-md px-3 py-1 font-medium transition-colors',
                    visualLayout === 'interactive'
                      ? 'bg-white text-[#5279C7] shadow-sm'
                      : 'text-[#5A6779] hover:text-[#202B3C]'
                  )}
                >
                  Interactive Viewer
                </button>
                <button
                  type="button"
                  onClick={() => setVisualLayout('triptych')}
                  className={cn(
                    'rounded-md px-3 py-1 font-medium transition-colors',
                    visualLayout === 'triptych'
                      ? 'bg-white text-[#5279C7] shadow-sm'
                      : 'text-[#5A6779] hover:text-[#202B3C]'
                  )}
                >
                  3-Panel Matrix
                </button>
              </div>
            )}
          </div>

          {/* Primary Visualization Centerpiece */}
          <div className="relative">
            {result && visualLayout === 'triptych' ? (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {[
                  {
                    title: 'Original Image',
                    subtitle: `${result.imageWidth}×${result.imageHeight}px`,
                    src: result.imageDataUrl,
                    overlay: null,
                  },
                  {
                    title: 'Anomaly Heatmap',
                    subtitle: 'Patch distance activation',
                    src: result.imageDataUrl,
                    overlay: result.anomalyHeatmapUrl,
                  },
                  {
                    title: 'Overlay View',
                    subtitle: 'Heatmap & contour overlay',
                    src: result.anomalyOverlayUrl || result.imageDataUrl,
                    overlay: null,
                  },
                ].map((panel) => (
                  <Card key={panel.title} className="overflow-hidden">
                    <div className="border-b border-[#D5DCE4] bg-[#F7F8FA] px-4 py-3">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-xs font-semibold text-[#202B3C]">{panel.title}</h3>
                        <a
                          href={panel.overlay ?? panel.src}
                          download={`${result.waferId}-${panel.title.toLowerCase().replace(/\s+/g, '-')}.png`}
                          title={`Download ${panel.title}`}
                          className="rounded p-1 text-[#5A6779] transition-colors hover:bg-[#E9EDF2] hover:text-[#5279C7]"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </a>
                      </div>
                      <p className="mt-0.5 text-[11px] text-[#5A6779]">{panel.subtitle}</p>
                    </div>
                    <div className="relative flex aspect-square items-center justify-center bg-[#202B3C] p-4">
                      <img
                        src={panel.src}
                        alt={panel.title}
                        className="max-h-full max-w-full rounded object-contain"
                      />
                      {panel.overlay && (
                        <img
                          src={panel.overlay}
                          alt="Anomaly heatmap"
                          className="pointer-events-none absolute inset-4 m-auto max-h-[calc(100%-2rem)] max-w-[calc(100%-2rem)] rounded object-contain"
                        />
                      )}
                    </div>
                  </Card>
                ))}
              </div>
            ) : (
              <WaferImageAnalyzer
                imageUrl={result?.imageDataUrl ?? stagedImage?.previewUrl ?? ''}
                anomalyHeatmapUrl={result?.anomalyHeatmapUrl}
                anomalyOverlayUrl={result?.anomalyOverlayUrl}
                waferId={result?.waferId ?? waferId}
                regions={result?.regions ?? []}
                hasAnalysis={Boolean(result)}
                hideUnsupportedTabs={true}
                localizationNote={result?.localizationNote}
                onDownloadSuccess={() =>
                  pushToast({
                    title: 'Anomaly visualization exported',
                    description: `${waferId} image saved.`,
                    variant: 'success',
                  })
                }
              />
            )}

            {isAnalyzing && (
              <div className="absolute inset-0 z-30 flex flex-col items-center justify-center rounded-xl bg-[#202B3C]/60 backdrop-blur-[2px]">
                <div className="w-72 rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] p-4 text-center shadow-xl">
                  <p className="text-xs font-semibold text-[#202B3C]">Running PatchCore Inference...</p>
                  <p className="mt-1 text-[11px] text-[#5A6779]">
                    Computing k-NN patch distances &amp; localization contours
                  </p>
                  <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-[#DCE6F5]">
                    <div className="h-full w-2/3 animate-pulse rounded-full bg-[#5279C7]" />
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Localized Defect Contours Table */}
          {result && result.regions.length > 0 && (
            <Card>
              <CardHeader
                title={`Localized Defect Contours (${result.regions.length})`}
                subtitle="Regions exceeding calibrated patch threshold"
                action={<Target className="h-4 w-4 text-[#D6A45D]" />}
              />
              <div className="overflow-x-auto bg-white">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#D5DCE4] bg-[#E9EDF2]/65 text-[11px] font-semibold uppercase text-[#5A6779]">
                    <tr>
                      <th className="px-4 py-2.5">Region</th>
                      <th className="px-4 py-2.5">Bounding Box (px)</th>
                      <th className="px-4 py-2.5">Area</th>
                      <th className="px-4 py-2.5">Peak Map Intensity</th>
                      <th className="px-4 py-2.5">Severity</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#D5DCE4]">
                    {result.regions.map((r) => (
                      <tr key={r.id} className="hover:bg-[#E9EDF2]/35">
                        <td className="px-4 py-2.5 font-mono font-semibold text-[#202B3C]">{r.id}</td>
                        <td className="px-4 py-2.5 font-mono text-[#5A6779]">
                          ({r.x_px}, {r.y_px}) · {r.width_px}×{r.height_px}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[#202B3C]">
                          {r.area_px} px ({r.area_percent}%)
                        </td>
                        <td className="px-4 py-2.5 font-mono font-semibold text-[#5279C7]">
                          {(r.anomaly_score ?? r.confidence).toFixed(3)}
                        </td>
                        <td className="px-4 py-2.5">
                          <SeverityBadge severity={r.severity} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
