import { useCallback, useEffect, useRef, useState } from 'react';
import { useDropzone, FileRejection } from 'react-dropzone';
import {
  UploadCloud,
  Play,
  Square,
  Trash2,
  CheckCircle2,
  AlertTriangle,
  Clock,
  FolderOpen,
  Layers,
  Target,
  ChevronDown,
  RotateCcw,
  Check,
  Server,
  Cpu,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';
import { useWaferStore } from '@/store/useWaferStore';
import {
  BatchPredictionResponse,
  InspectionRecord,
} from '@/types/wafer';
import { getDefectCatalogInfo, isNominalWaferClass } from '@/data/waferCatalog';
import { formatBytes, formatConfidencePercent, formatDateTime } from '@/utils/formatters';
import {
  ApiConnectionError,
  ApiModelUnavailableError,
  ApiRequestError,
  batchPredictWafers,
  mapBackendPredictionToRecord,
  predictAnomaly,
  predictWaferDefect,
  runCompleteInspection,
} from '@/services/api';
import { WaferImageAnalyzer } from '@/components/inspection/WaferImageAnalyzer';
import { AnomalyScoreGauge } from '@/components/inspection/AnomalyScoreGauge';
import { Card, CardContent, CardHeader } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge, SeverityBadge, StatusBadge } from '@/components/ui/Badge';
import { PageHeader } from '@/components/ui/PageHeader';
import { cn } from '@/utils/cn';
import {
  ACCEPTED_DROPZONE_TYPES,
  MAX_IMAGE_FILE_SIZE_BYTES,
  UNSUPPORTED_IMAGE_MESSAGE,
  UNSUPPORTED_IMAGE_TITLE,
  validateImageDomainFile,
} from '@/utils/imageDomainValidator';

type InspectionModeId = 'complete' | 'classification' | 'anomaly';
type RuntimeEngineStatus = 'Ready' | 'Loading' | 'Unavailable' | 'Error';

interface LoadedFileInfo {
  file: File | null;
  fileName: string;
  fileSize: number;
  fileType: string;
  width: number;
  height: number;
  dataUrl: string;
}

function generateWaferId() {
  const num = Math.floor(1000 + Math.random() * 8999);
  return `WFR-300-${num}A`;
}

function getEngineStatus(
  backendStatus: string,
  loaded: boolean,
  trainingStatus: string
): RuntimeEngineStatus {
  if (backendStatus === 'checking') return 'Loading';
  if (backendStatus === 'disconnected') return 'Error';
  if (loaded) return 'Ready';
  if (trainingStatus === 'error') return 'Error';
  return 'Unavailable';
}

function getEngineBadgeVariant(status: RuntimeEngineStatus) {
  if (status === 'Ready') return 'secondary' as const;
  if (status === 'Loading') return 'outline' as const;
  if (status === 'Error') return 'critical' as const;
  return 'warning' as const;
}

function getEngineDotClass(status: RuntimeEngineStatus) {
  if (status === 'Ready') return 'bg-[#54A69A]';
  if (status === 'Loading') return 'bg-[#5279C7] animate-pulse';
  if (status === 'Error') return 'bg-[#D46F78]';
  return 'bg-[#D6A45D]';
}

export function WaferInspectionPage() {
  const settings = useWaferStore((s) => s.settings);
  const backendStatus = useWaferStore((s) => s.backendStatus);
  const modelLoaded = useWaferStore((s) => s.modelLoaded);
  const trainingStatus = useWaferStore((s) => s.trainingStatus);
  const anomalyModelLoaded = useWaferStore((s) => s.anomalyModelLoaded);
  const anomalyTrainingStatus = useWaferStore((s) => s.anomalyTrainingStatus);
  const addInspection = useWaferStore((s) => s.addInspection);
  const reopenedInspection = useWaferStore((s) => s.reopenedInspection);
  const setReopenedInspection = useWaferStore((s) => s.setReopenedInspection);
  const pushToast = useWaferStore((s) => s.pushToast);

  const [selectedMode, setSelectedMode] = useState<InspectionModeId>('complete');

  const [loadedImage, setLoadedImage] = useState<LoadedFileInfo | null>(null);
  const [waferId, setWaferId] = useState<string>(generateWaferId);
  const [lotId, setLotId] = useState<string>('LOT-2412-N4');
  const [fabLine, setFabLine] = useState<string>('FAB-01 / Bay C');
  const [processStep, setProcessStep] = useState<string>('ETCH-POLY-04');
  const [notes, setNotes] = useState<string>('');

  const [isInspecting, setIsInspecting] = useState(false);
  const [wasCancelled, setWasCancelled] = useState(false);
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState('');
  const [errorTitle, setErrorTitle] = useState<string>('Inspection Could Not Complete');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [resultRecord, setResultRecord] = useState<InspectionRecord | null>(null);

  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [batchRunning, setBatchRunning] = useState(false);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const batchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (reopenedInspection) {
      setLoadedImage({
        file: null,
        fileName: reopenedInspection.fileName,
        fileSize: reopenedInspection.fileSize,
        fileType: reopenedInspection.fileType,
        width: reopenedInspection.imageWidth,
        height: reopenedInspection.imageHeight,
        dataUrl: reopenedInspection.imageDataUrl,
      });
      setWaferId(reopenedInspection.waferId);
      setLotId(reopenedInspection.lotId);
      setFabLine(reopenedInspection.fabLine);
      setProcessStep(reopenedInspection.processStep);
      setNotes(reopenedInspection.notes ?? '');
      setResultRecord(reopenedInspection);
      if (reopenedInspection.inspectionMode) {
        setSelectedMode(reopenedInspection.inspectionMode);
      }
      setWasCancelled(false);
      setErrorTitle('Inspection Could Not Complete');
      setErrorMsg(null);
      setReopenedInspection(null);
      pushToast({
        title: `Loaded ${reopenedInspection.waferId}`,
        description: 'Historical inspection opened in analyzer.',
        variant: 'info',
      });
    }
  }, [reopenedInspection, setReopenedInspection, pushToast]);

  const resnetStatus = getEngineStatus(backendStatus, modelLoaded, trainingStatus);
  const patchcoreStatus = getEngineStatus(backendStatus, anomalyModelLoaded, anomalyTrainingStatus);
  const completeStatus: RuntimeEngineStatus =
    backendStatus === 'checking'
      ? 'Loading'
      : backendStatus === 'disconnected'
      ? 'Error'
      : modelLoaded && anomalyModelLoaded
      ? 'Ready'
      : modelLoaded || anomalyModelLoaded
      ? 'Ready'
      : 'Unavailable';

  const modeCards: {
    id: InspectionModeId;
    name: string;
    category: string;
    description: string;
    modelsTag: string;
    icon: typeof Layers;
    status: RuntimeEngineStatus;
  }[] = [
    {
      id: 'complete',
      name: 'Complete AI',
      category: 'DUAL-MODEL PIPELINE',
      description: 'Runs ResNet18 classification and PatchCore anomaly detection independently.',
      modelsTag: 'ResNet18 + PatchCore',
      icon: Cpu,
      status: completeStatus,
    },
    {
      id: 'classification',
      name: 'Classification',
      category: 'RESNET18 ONLY',
      description: 'Supervised 9-class wafer defect classification with Grad-CAM attention.',
      modelsTag: 'ResNet18',
      icon: Layers,
      status: resnetStatus,
    },
    {
      id: 'anomaly',
      name: 'Anomaly Detection',
      category: 'PATCHCORE ONLY',
      description: 'Unsupervised surface anomaly scoring, heatmap, and contour localization.',
      modelsTag: 'PatchCore',
      icon: Target,
      status: patchcoreStatus,
    },
  ];

  const readImageDimensions = (dataUrl: string): Promise<{ width: number; height: number }> =>
    new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve({ width: img.naturalWidth, height: img.naturalHeight });
      img.onerror = () => resolve({ width: 224, height: 224 });
      img.src = dataUrl;
    });

  const onDropAccepted = useCallback(
    async (acceptedFiles: File[]) => {
      const file = acceptedFiles[0];
      if (!file) return;
      setErrorMsg(null);
      setErrorTitle('Inspection Could Not Complete');
      setResultRecord(null);
      setBatchResult(null);
      setWasCancelled(false);

      const validation = await validateImageDomainFile(file);
      if (!validation.supported) {
        const title = validation.title ?? UNSUPPORTED_IMAGE_TITLE;
        const msg = validation.message || UNSUPPORTED_IMAGE_MESSAGE;
        setLoadedImage(null);
        setProgress(0);
        setProgressLabel('');
        setErrorTitle(title);
        setErrorMsg(msg);
        pushToast({
          title,
          description: msg,
          variant: 'error',
        });
        return;
      }

      if (selectedMode !== 'complete') {
        if (validation.domain === 'wm811k_wafer_map') {
          setSelectedMode('classification');
        } else if (validation.domain === 'semiconductor_microscopy') {
          setSelectedMode('anomaly');
        }
      }

      const reader = new FileReader();
      reader.onload = async () => {
        const dataUrl = String(reader.result);
        const dims = await readImageDimensions(dataUrl);
        setLoadedImage({
          file,
          fileName: file.name,
          fileSize: file.size,
          fileType: file.type || 'image/png',
          width: dims.width,
          height: dims.height,
          dataUrl,
        });
        setWaferId(generateWaferId());
        pushToast({
          title: 'Wafer image validated',
          description: `${file.name} (${dims.width}×${dims.height}px)`,
          variant: 'success',
        });
      };
      reader.readAsDataURL(file);
    },
    [pushToast, selectedMode]
  );

  const onDropRejected = useCallback(
    (rejections: FileRejection[]) => {
      const firstErr = rejections[0]?.errors[0];
      const isTooLarge = firstErr?.code === 'file-too-large';
      const title = isTooLarge ? 'File Too Large' : 'Unsupported File Format';
      const msg = isTooLarge
        ? 'Image exceeds the 20 MB maximum upload limit.'
        : `Upload rejected: ${firstErr?.message ?? 'Unsupported file format.'} Supported: PNG, JPG, JPEG, WEBP, BMP, TIFF.`;
      setLoadedImage(null);
      setResultRecord(null);
      setBatchResult(null);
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
    noClick: Boolean(loadedImage),
  });

  const handleClearUpload = () => {
    if (isInspecting) abortRef.current?.abort();
    setLoadedImage(null);
    setResultRecord(null);
    setErrorTitle('Inspection Could Not Complete');
    setErrorMsg(null);
    setProgress(0);
    setProgressLabel('');
    setWasCancelled(false);
  };

  const handleResetWorkspace = () => {
    handleClearUpload();
    setWaferId(generateWaferId());
    setNotes('');
    setBatchResult(null);
  };

  const handleCancelInspection = () => {
    abortRef.current?.abort();
    setIsInspecting(false);
    setWasCancelled(true);
    setProgress(0);
    setProgressLabel('Inspection cancelled');
    pushToast({
      title: 'Inspection cancelled',
      description: 'Request aborted before completion.',
      variant: 'warning',
    });
  };

  const dataUrlToFile = async (dataUrl: string, fileName: string): Promise<File> => {
    const res = await fetch(dataUrl);
    const blob = await res.blob();
    return new File([blob], fileName, { type: blob.type || 'image/png' });
  };

  const isSelectedEngineReady =
    selectedMode === 'complete'
      ? modelLoaded || anomalyModelLoaded
      : selectedMode === 'classification'
      ? modelLoaded
      : anomalyModelLoaded;

  const handleStartInspection = async () => {
    if (!loadedImage || backendStatus === 'disconnected' || !isSelectedEngineReady) return;
    setErrorMsg(null);
    setWasCancelled(false);
    setErrorTitle('Inspection Could Not Complete');

    const fileToSend =
      loadedImage.file ?? (await dataUrlToFile(loadedImage.dataUrl, loadedImage.fileName));

    const validation = await validateImageDomainFile(fileToSend);
    if (!validation.supported) {
      const title = validation.title ?? UNSUPPORTED_IMAGE_TITLE;
      const msg = validation.message || UNSUPPORTED_IMAGE_MESSAGE;
      setLoadedImage(null);
      setResultRecord(null);
      setBatchResult(null);
      setProgress(0);
      setProgressLabel('');
      setErrorTitle(title);
      setErrorMsg(msg);
      pushToast({
        title,
        description: msg,
        variant: 'error',
      });
      return;
    }

    setIsInspecting(true);
    setProgress(25);
    setProgressLabel(
      selectedMode === 'complete'
        ? 'Running ResNet18 + PatchCore independently...'
        : selectedMode === 'anomaly'
        ? 'Scoring wafer with PatchCore...'
        : 'Classifying wafer pattern with ResNet18...'
    );

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      setProgress(65);
      const common = {
        apiBaseUrl: settings.apiBaseUrl,
        file: fileToSend,
        waferId: waferId.trim() || generateWaferId(),
        lotId: lotId.trim() || 'LOT-DEFAULT',
        fabLine,
        processStep,
        notes: notes.trim() || undefined,
        confidenceThreshold: settings.confidenceThreshold,
        anomalyThreshold: null,
        signal: controller.signal,
      };

      const record =
        selectedMode === 'complete'
          ? await runCompleteInspection(common)
          : selectedMode === 'anomaly'
          ? await predictAnomaly(common)
          : await predictWaferDefect(common);

      setProgress(100);
      setProgressLabel('Inspection complete');
      setResultRecord(record);
      addInspection(record);

      pushToast({
        title: `Verdict: ${record.unifiedStatus ?? record.predictedClass}`,
        description: `Completed in ${record.processingTime.toFixed(3)}s`,
        variant:
          record.unifiedStatus === 'Normal' || isNominalWaferClass(record.predictedClass)
            ? 'success'
            : 'warning',
      });
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') return;

      setResultRecord(null);
      let msg = err instanceof Error ? err.message : 'Unexpected inspection error.';
      if (err instanceof ApiRequestError && err.status === 422) {
        setLoadedImage(null);
        setErrorTitle(UNSUPPORTED_IMAGE_TITLE);
        msg = err.message || UNSUPPORTED_IMAGE_MESSAGE;
      } else if (err instanceof ApiModelUnavailableError) {
        msg = `Model unavailable: ${err.message}`;
      } else if (err instanceof ApiConnectionError) {
        msg = `Backend offline: ${err.message}`;
      }
      setErrorMsg(msg);
      pushToast({
        title:
          err instanceof ApiRequestError && err.status === 422
            ? UNSUPPORTED_IMAGE_TITLE
            : 'Inspection failed',
        description: msg,
        variant: 'error',
      });
    } finally {
      setIsInspecting(false);
    }
  };

  const handleBatchUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const selected = Array.from(files);
    setBatchResult(null);
    setErrorMsg(null);
    setErrorTitle('Inspection Could Not Complete');

    for (const file of selected) {
      const validation = await validateImageDomainFile(file);
      if (!validation.supported) {
        setLoadedImage(null);
        setResultRecord(null);
        setBatchFiles([]);
        setErrorTitle(UNSUPPORTED_IMAGE_TITLE);
        setErrorMsg(`${file.name}: ${UNSUPPORTED_IMAGE_MESSAGE}`);
        pushToast({
          title: UNSUPPORTED_IMAGE_TITLE,
          description: `${file.name}: ${UNSUPPORTED_IMAGE_MESSAGE}`,
          variant: 'error',
        });
        return;
      }
    }

    setBatchFiles(selected);
    setBatchRunning(true);

    try {
      const res = await batchPredictWafers({
        apiBaseUrl: settings.apiBaseUrl,
        files: selected,
        lotId,
        fabLine,
        processStep,
        confidenceThreshold: settings.confidenceThreshold,
      });
      setBatchResult(res);
      res.results.forEach((item) => {
        if (item.success && item.prediction) {
          addInspection(mapBackendPredictionToRecord(settings.apiBaseUrl, item.prediction));
        }
      });
      pushToast({
        title: `Batch complete: ${res.succeeded}/${res.total_files}`,
        description: `Total time ${res.total_inference_time.toFixed(2)}s`,
        variant: res.failed === 0 ? 'success' : 'warning',
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Batch prediction failed.';
      setErrorMsg(msg);
      pushToast({
        title: 'Batch prediction failed',
        description: msg,
        variant: 'error',
      });
    } finally {
      setBatchRunning(false);
    }
  };

  const inspectionStatusLabel = isInspecting
    ? 'Running'
    : wasCancelled
    ? 'Cancelled'
    : resultRecord
    ? 'Completed'
    : 'Idle';

  const inspectionStatusVariant = isInspecting
    ? ('primary' as const)
    : wasCancelled
    ? ('warning' as const)
    : resultRecord
    ? ('secondary' as const)
    : ('outline' as const);

  const backendHealthBadge =
    backendStatus === 'connected'
      ? { label: 'API Connected', variant: 'secondary' as const }
      : backendStatus === 'checking'
      ? { label: 'API Checking', variant: 'outline' as const }
      : backendStatus === 'untrained'
      ? { label: 'API Untrained', variant: 'warning' as const }
      : { label: 'API Offline', variant: 'critical' as const };

  const catalogInfo =
    resultRecord && resultRecord.predictedClass !== 'Unclassified'
      ? getDefectCatalogInfo(resultRecord.predictedClass)
      : null;

  const unifiedBadgeVariant =
    resultRecord?.unifiedStatus === 'Normal'
      ? ('secondary' as const)
      : resultRecord?.unifiedStatus === 'Known Defect Detected'
      ? ('critical' as const)
      : ('warning' as const);

  const canStartInspection =
    Boolean(loadedImage) &&
    !isInspecting &&
    backendStatus !== 'disconnected' &&
    isSelectedEngineReady;

  return (
    <div className="space-y-6">
      {/* A. Page Header */}
      <PageHeader
        title="Wafer Inspection"
        description="AI-powered semiconductor defect inspection and analysis."
        badge={
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant={inspectionStatusVariant}>{inspectionStatusLabel}</Badge>
            <Badge variant={backendHealthBadge.variant}>
              <Server className="h-3 w-3" />
              {backendHealthBadge.label}
            </Badge>
          </div>
        }
        actions={
          <>
            <input
              ref={batchInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,image/png,image/jpeg,image/webp,image/bmp,image/tiff"
              multiple
              className="hidden"
              onChange={(e) => void handleBatchUpload(e.target.files)}
            />
            <Button
              variant="outline"
              size="sm"
              onClick={() => batchInputRef.current?.click()}
              disabled={batchRunning || backendStatus === 'disconnected'}
            >
              <Layers className="h-3.5 w-3.5" />
              {batchRunning ? `Batch (${batchFiles.length})...` : 'Batch Predict'}
            </Button>
            {isInspecting ? (
              <Button variant="danger" size="sm" onClick={handleCancelInspection}>
                <Square className="h-3.5 w-3.5 fill-current" />
                Cancel Inspection
              </Button>
            ) : (
              <Button
                variant="primary"
                size="sm"
                disabled={!canStartInspection}
                onClick={handleStartInspection}
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                Start Inspection
              </Button>
            )}
          </>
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

      {batchResult && (
        <Card>
          <CardHeader
            title={`Batch Summary (${batchResult.succeeded}/${batchResult.total_files})`}
            subtitle={`Runtime ${batchResult.total_inference_time.toFixed(2)}s`}
            action={
              <Button variant="ghost" size="sm" onClick={() => setBatchResult(null)}>
                Dismiss
              </Button>
            }
          />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#D5DCE4] bg-[#E9EDF2]/65 text-[11px] font-semibold uppercase text-[#5A6779]">
                <tr>
                  <th className="px-4 py-2.5">File</th>
                  <th className="px-4 py-2.5">Wafer ID</th>
                  <th className="px-4 py-2.5">Predicted Class</th>
                  <th className="px-4 py-2.5">Confidence</th>
                  <th className="px-4 py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#D5DCE4]">
                {batchResult.results.map((item, i) => (
                  <tr key={i} className="hover:bg-[#E9EDF2]/35">
                    <td className="px-4 py-2.5 font-medium text-[#202B3C]">{item.filename}</td>
                    <td className="px-4 py-2.5 font-mono text-[#5A6779]">{item.wafer_id}</td>
                    <td className="px-4 py-2.5 font-semibold text-[#202B3C]">
                      {item.success && item.prediction ? item.prediction.predicted_class : 'Error'}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[#5279C7]">
                      {item.success && item.prediction
                        ? formatConfidencePercent(item.prediction.confidence, true)
                        : '—'}
                    </td>
                    <td className="px-4 py-2.5">
                      {item.success && item.prediction ? (
                        <StatusBadge status={item.prediction.status} />
                      ) : (
                        <span className="text-[#D46F78]">{item.error}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {/* B. Inspection Mode Selection — Complete AI, Classification, Anomaly Detection */}
      <section aria-labelledby="model-selection-heading" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2
            id="model-selection-heading"
            className="text-xs font-semibold uppercase tracking-[0.08em] text-[#5A6779]"
          >
            Select Inspection Mode
          </h2>
          <Badge variant="outline">
            Active:{' '}
            {selectedMode === 'complete'
              ? 'Complete AI (ResNet18 + PatchCore)'
              : selectedMode === 'classification'
              ? 'Classification (ResNet18)'
              : 'Anomaly Detection (PatchCore)'}
          </Badge>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {modeCards.map((card) => {
            const Icon = card.icon;
            const isSelected = selectedMode === card.id;
            return (
              <button
                key={card.id}
                type="button"
                onClick={() => setSelectedMode(card.id)}
                aria-pressed={isSelected}
                className={cn(
                  'group flex h-full min-h-[168px] flex-col justify-between rounded-xl border p-5 text-left transition-all duration-150 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#5279C7]/40',
                  isSelected
                    ? 'border-[#5279C7] bg-[#EEF3FA] ring-2 ring-[#5279C7]/20 shadow-[0_8px_20px_-6px_rgba(82,121,199,0.22)]'
                    : 'border-[#D5DCE4] bg-[#F7F8FA] shadow-card hover:border-[#B6C2D1] hover:bg-white hover:shadow-card-hover'
                )}
              >
                <div className="flex w-full items-start justify-between gap-3">
                  <div
                    className={cn(
                      'flex h-11 w-11 shrink-0 items-center justify-center rounded-xl transition-colors',
                      isSelected
                        ? 'bg-[#5279C7] text-white shadow-sm'
                        : 'bg-[#E9EDF2] text-[#303E52] group-hover:bg-[#DCE6F5] group-hover:text-[#5279C7]'
                    )}
                  >
                    <Icon className="h-5 w-5" />
                  </div>
                  <Badge variant={getEngineBadgeVariant(card.status)}>
                    <span className={cn('h-1.5 w-1.5 rounded-full', getEngineDotClass(card.status))} />
                    {card.status}
                  </Badge>
                </div>

                <div className="mt-4">
                  <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#5A6779]">
                    {card.category}
                  </p>
                  <div className="mt-1 flex items-center justify-between gap-2">
                    <h3 className="text-base font-semibold tracking-tight text-[#202B3C]">
                      {card.name}
                    </h3>
                    {isSelected && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-[#5279C7] px-2 py-0.5 text-[10px] font-medium text-white">
                        <Check className="h-3 w-3" />
                        Active
                      </span>
                    )}
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#5A6779]">{card.description}</p>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* C, D & E. Balanced Two-Column Inspection Workspace */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* LEFT COLUMN — Inspection Configuration */}
        <div className="space-y-5 xl:col-span-5">
          {/* 1. Image Upload */}
          <Card>
            <CardHeader
              title="Wafer Image"
              subtitle="PNG, JPG, JPEG, WEBP, BMP, TIFF · Max 20 MB"
              action={
                loadedImage && (
                  <div className="flex items-center gap-1.5">
                    <Button variant="ghost" size="sm" onClick={handleResetWorkspace} title="Reset workspace">
                      <RotateCcw className="h-3.5 w-3.5" />
                      Reset
                    </Button>
                    <Button variant="ghost" size="sm" onClick={handleClearUpload} title="Remove image">
                      <Trash2 className="h-3.5 w-3.5 text-[#D46F78]" />
                      Remove
                    </Button>
                  </div>
                )
              }
            />
            <CardContent>
              <div
                {...getRootProps()}
                className={cn(
                  'group flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition-all',
                  isDragActive
                    ? 'border-[#5279C7] bg-[#EEF3FA]'
                    : loadedImage
                    ? 'border-[#D5DCE4] bg-white'
                    : 'border-[#C5D0DE] bg-[#E9EDF2]/45 hover:border-[#5279C7] hover:bg-[#EEF3FA]/50'
                )}
              >
                <input {...getInputProps()} />
                {!loadedImage ? (
                  <>
                    <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-[#EEF3FA] text-[#5279C7] transition-transform group-hover:scale-105">
                      <UploadCloud className="h-6 w-6" />
                    </div>
                    <p className="mt-3 text-sm font-semibold text-[#202B3C]">
                      {isDragActive ? 'Drop wafer image here' : 'Drag and drop wafer image'}
                    </p>
                    <p className="mt-1 text-xs text-[#5A6779]">
                      Wafer-map or microscopy surface capture
                    </p>
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      className="mt-4"
                      onClick={(e) => {
                        e.stopPropagation();
                        open();
                      }}
                    >
                      <FolderOpen className="h-3.5 w-3.5" />
                      Browse Files
                    </Button>
                  </>
                ) : (
                  <div className="flex w-full items-center gap-4 text-left">
                    <img
                      src={loadedImage.dataUrl}
                      alt={loadedImage.fileName}
                      className="h-20 w-20 shrink-0 rounded-lg border border-[#D5DCE4] bg-[#202B3C] object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-semibold text-[#202B3C]">
                        {loadedImage.fileName}
                      </p>
                      <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 font-mono text-xs text-[#5A6779]">
                        <span>
                          {loadedImage.width}×{loadedImage.height}px
                        </span>
                        <span>{formatBytes(loadedImage.fileSize)}</span>
                        <span className="uppercase">
                          {loadedImage.fileType.replace('image/', '')}
                        </span>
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
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          {/* 2. Inspection Configuration */}
          <Card>
            <CardHeader title="Inspection Configuration" subtitle="Active pipeline thresholds" />
            <CardContent className="space-y-3">
              <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white px-3.5 py-2.5 text-xs">
                <span className="font-medium text-[#202B3C]">Execution Pipeline</span>
                <Badge variant="primary">
                  {selectedMode === 'complete'
                    ? 'ResNet18 + PatchCore'
                    : selectedMode === 'classification'
                    ? 'ResNet18 Only'
                    : 'PatchCore Only'}
                </Badge>
              </div>

              {(selectedMode === 'classification' || selectedMode === 'complete') && (
                <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white px-3.5 py-2.5 text-xs">
                  <span className="font-medium text-[#202B3C]">ResNet18 Review Threshold</span>
                  <span className="font-mono font-semibold text-[#5279C7]">
                    {(settings.confidenceThreshold * 100).toFixed(0)}%
                  </span>
                </div>
              )}

              {(selectedMode === 'anomaly' || selectedMode === 'complete') && (
                <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white px-3.5 py-2.5 text-xs">
                  <span className="font-medium text-[#202B3C]">PatchCore Boundary</span>
                  <Badge variant={anomalyModelLoaded ? 'secondary' : 'outline'}>
                    {anomalyModelLoaded ? 'Calibrated' : 'Pending'}
                  </Badge>
                </div>
              )}
            </CardContent>
          </Card>

          {/* 3. Wafer & Lot Metadata */}
          <Card>
            <CardHeader title="Wafer & Lot Metadata" subtitle="Recorded with inspection result" />
            <CardContent className="space-y-3">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-[11px] font-medium text-[#5A6779]">Wafer ID</label>
                  <input
                    type="text"
                    value={waferId}
                    onChange={(e) => setWaferId(e.target.value)}
                    className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-2.5 font-mono text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#5A6779]">Lot ID</label>
                  <input
                    type="text"
                    value={lotId}
                    onChange={(e) => setLotId(e.target.value)}
                    className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-2.5 font-mono text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-[11px] font-medium text-[#5A6779]">Fab Line</label>
                  <select
                    value={fabLine}
                    onChange={(e) => setFabLine(e.target.value)}
                    className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-2.5 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                  >
                    <option>FAB-01 / Bay C</option>
                    <option>FAB-01 / Bay B</option>
                    <option>FAB-02 / Bay A</option>
                    <option>FAB-03 / Bay D</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-[#5A6779]">Process Step</label>
                  <select
                    value={processStep}
                    onChange={(e) => setProcessStep(e.target.value)}
                    className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-2.5 font-mono text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                  >
                    <option>ETCH-POLY-04</option>
                    <option>CMP-CU-02</option>
                    <option>LITHO-EUV-01</option>
                    <option>DEP-CVD-05</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-[#5A6779]">
                  Operator Notes (Optional)
                </label>
                <input
                  type="text"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Chamber tool ID or inspection note..."
                  className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-2.5 text-xs text-[#202B3C] placeholder-[#8A97A8] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                />
              </div>

              {isInspecting && (
                <div className="rounded-lg border border-[#C9D7EE] bg-[#EEF3FA] p-3">
                  <div className="flex items-center justify-between text-xs font-medium text-[#5279C7]">
                    <span className="truncate">{progressLabel}</span>
                    <span className="font-mono">{progress}%</span>
                  </div>
                  <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#DCE6F5]">
                    <div
                      className="h-full rounded-full bg-[#5279C7] transition-all duration-300"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                </div>
              )}

              <div className="pt-1">
                {isInspecting ? (
                  <Button
                    variant="danger"
                    className="h-11 w-full"
                    onClick={handleCancelInspection}
                  >
                    <Square className="h-4 w-4 fill-current" />
                    Cancel Inspection
                  </Button>
                ) : (
                  <Button
                    variant="primary"
                    className="h-11 w-full text-sm font-semibold"
                    disabled={!canStartInspection}
                    onClick={handleStartInspection}
                  >
                    <Play className="h-4 w-4 fill-current" />
                    Start Inspection
                  </Button>
                )}
              </div>
            </CardContent>
          </Card>

          {/* 4. Compact Model Status Panel */}
          <Card className="p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#5A6779]">
                Engine Runtime Status
              </span>
              <span className="font-mono text-[11px] text-[#5A6779]">Live Health</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {[
                { name: 'ResNet18', status: resnetStatus },
                { name: 'PatchCore', status: patchcoreStatus },
              ].map((eng) => (
                <div
                  key={eng.name}
                  className="flex flex-col justify-between rounded-lg border border-[#D5DCE4] bg-white px-3 py-2"
                >
                  <span className="text-xs font-semibold text-[#202B3C]">{eng.name}</span>
                  <span className="mt-1 inline-flex items-center gap-1.5 text-[11px] font-medium text-[#5A6779]">
                    <span className={cn('h-1.5 w-1.5 rounded-full', getEngineDotClass(eng.status))} />
                    {eng.status}
                  </span>
                </div>
              ))}
            </div>
          </Card>
        </div>

        {/* RIGHT COLUMN — Spacious Image Visualization Centerpiece */}
        <div className="space-y-5 xl:col-span-7">
          {loadedImage ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] px-4 py-2.5 text-xs shadow-card">
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                  <span className="font-mono font-semibold text-[#202B3C]">
                    {waferId || 'WFR-UNSET'}
                  </span>
                  <span className="text-[#5A6779]">
                    Lot <span className="font-mono font-medium text-[#202B3C]">{lotId}</span>
                  </span>
                  <span className="font-mono text-[#5A6779]">
                    {loadedImage.width}×{loadedImage.height}px · {formatBytes(loadedImage.fileSize)}
                  </span>
                </div>
                <Badge variant="primary">
                  {selectedMode === 'complete'
                    ? 'Complete AI · ResNet18 + PatchCore'
                    : selectedMode === 'classification'
                    ? 'ResNet18 Classification'
                    : 'PatchCore Anomaly Detection'}
                </Badge>
              </div>

              <div className="relative">
                <WaferImageAnalyzer
                  imageUrl={loadedImage.dataUrl}
                  gradcamHeatmapUrl={resultRecord?.heatmapUrl}
                  gradcamOverlayUrl={resultRecord?.gradcamOverlayUrl}
                  anomalyHeatmapUrl={resultRecord?.anomalyHeatmapUrl}
                  anomalyOverlayUrl={resultRecord?.anomalyOverlayUrl}
                  waferId={waferId}
                  predictedClass={resultRecord?.predictedClass}
                  confidence={resultRecord?.confidence}
                  regions={resultRecord?.regions ?? []}
                  hasAnalysis={Boolean(resultRecord)}
                  explainabilityNote={resultRecord?.explainabilityNote}
                  localizationNote={resultRecord?.localizationNote}
                  onDownloadSuccess={() =>
                    pushToast({
                      title: 'Visualization exported',
                      description: `${waferId} image saved.`,
                      variant: 'success',
                    })
                  }
                />
                {isInspecting && (
                  <div className="absolute inset-0 z-30 flex flex-col items-center justify-center rounded-xl bg-[#202B3C]/60 backdrop-blur-[2px]">
                    <div className="w-72 rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] p-4 text-center shadow-xl">
                      <p className="text-xs font-semibold text-[#202B3C]">{progressLabel}</p>
                      <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-[#DCE6F5]">
                        <div
                          className="h-full rounded-full bg-[#5279C7] transition-all duration-300"
                          style={{ width: `${progress}%` }}
                        />
                      </div>
                      <p className="mt-1.5 font-mono text-[11px] font-semibold text-[#5279C7]">
                        {progress}%
                      </p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="flex min-h-[560px] flex-col items-center justify-center rounded-xl border border-dashed border-[#C5D0DE] bg-[#F7F8FA] p-10 text-center shadow-card">
              {/* Clean Wafer Inspection Reticle Illustration */}
              <div className="relative flex h-24 w-24 items-center justify-center rounded-2xl bg-[#E9EDF2] text-[#303E52]">
                <svg
                  viewBox="0 0 80 80"
                  className="h-16 w-16"
                  fill="none"
                  aria-hidden="true"
                >
                  <circle cx="40" cy="40" r="28" stroke="#5279C7" strokeWidth="2" strokeDasharray="4 3" />
                  <circle cx="40" cy="40" r="18" stroke="#303E52" strokeWidth="1.5" strokeOpacity="0.45" />
                  <path d="M40 6v10M40 64v10M6 40h10M64 40h10" stroke="#54A69A" strokeWidth="2" strokeLinecap="round" />
                  <rect x="33" y="33" width="14" height="14" rx="2" stroke="#5279C7" strokeWidth="2" fill="#EEF3FA" />
                </svg>
              </div>
              <h3 className="mt-5 text-base font-semibold text-[#202B3C]">
                Image Inspection Viewer
              </h3>
              <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-[#5A6779]">
                Upload a wafer-map or semiconductor microscopy capture to preview, zoom, and visualize model overlays.
              </p>
              <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                {['PNG', 'JPG', 'JPEG', 'WEBP', 'BMP', 'TIFF', 'Max 20 MB'].map((tag) => (
                  <span
                    key={tag}
                    className="rounded-full border border-[#D5DCE4] bg-white px-2.5 py-0.5 font-mono text-[11px] text-[#5A6779]"
                  >
                    {tag}
                  </span>
                ))}
              </div>
              <Button variant="primary" size="sm" className="mt-5" onClick={open}>
                <FolderOpen className="h-3.5 w-3.5" />
                Select Wafer Image
              </Button>
            </div>
          )}

          {/* F. Independent Model Results Presentation */}
          {resultRecord && (
            <div className="space-y-5">
              {/* Run Summary Header (Timestamp, Mode, Latency, Executed Models — no merged numeric score) */}
              <Card
                className={cn(
                  'border-l-4 p-4',
                  resultRecord.unifiedStatus === 'Normal' ||
                    (resultRecord.inspectionMode === 'classification' &&
                      isNominalWaferClass(resultRecord.predictedClass)) ||
                    (resultRecord.inspectionMode === 'anomaly' && resultRecord.anomalyDetected === false)
                    ? 'border-l-[#54A69A]'
                    : resultRecord.unifiedStatus === 'Known Defect Detected' ||
                      resultRecord.anomalyDetected === true
                    ? 'border-l-[#D46F78]'
                    : 'border-l-[#D6A45D]'
                )}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold uppercase tracking-wider text-[#5A6779]">
                        Inspection Summary
                      </span>
                      {resultRecord.unifiedStatus && (
                        <Badge variant={unifiedBadgeVariant}>{resultRecord.unifiedStatus}</Badge>
                      )}
                      <Badge variant="outline">
                        {resultRecord.inspectionMode === 'complete'
                          ? 'Complete AI · ResNet18 + PatchCore'
                          : resultRecord.inspectionMode === 'anomaly'
                          ? 'PatchCore Anomaly Detection'
                          : 'ResNet18 Classification'}
                      </Badge>
                    </div>
                    {resultRecord.decisionRationale && (
                      <p className="text-xs text-[#5A6779]">{resultRecord.decisionRationale}</p>
                    )}
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-0.5 font-mono text-[11px] text-[#5A6779]">
                      <span>Timestamp: {formatDateTime(resultRecord.timestamp)}</span>
                      {resultRecord.modelArchitecture && (
                        <span>Classifier: {resultRecord.modelArchitecture}</span>
                      )}
                      {resultRecord.anomalyArchitecture && (
                        <span>Detector: {resultRecord.anomalyArchitecture}</span>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 rounded-lg border border-[#D5DCE4] bg-white px-2.5 py-1 font-mono text-xs text-[#202B3C]">
                    <Clock className="h-3.5 w-3.5 text-[#54A69A]" />
                    {resultRecord.processingTime.toFixed(3)}s
                  </div>
                </div>
              </Card>

              {/* Model 1: Independent ResNet18 Classification Results */}
              {(resultRecord.inspectionMode === 'classification' ||
                (resultRecord.inspectionMode === 'complete' &&
                  resultRecord.classificationAvailable !== false)) && (
                <Card>
                  <CardHeader
                    title="ResNet18 · Supervised Defect Classification"
                    subtitle={
                      resultRecord.modelArchitecture
                        ? `${resultRecord.modelArchitecture}${resultRecord.modelVersion ? ` · ${resultRecord.modelVersion}` : ''}`
                        : 'WM-811K 9-Class Pattern Classifier + Grad-CAM'
                    }
                    action={<SeverityBadge severity={resultRecord.classificationSeverity ?? resultRecord.severity} />}
                  />
                  <CardContent className="space-y-4">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      <div className="rounded-lg border border-[#D5DCE4] bg-white p-3.5">
                        <span className="text-[11px] font-medium text-[#5A6779]">
                          Predicted Defect Category
                        </span>
                        <p className="mt-1 text-base font-bold text-[#202B3C]">
                          {resultRecord.predictedClass}
                        </p>
                      </div>
                      <div className="rounded-lg border border-[#D5DCE4] bg-white p-3.5">
                        <span className="text-[11px] font-medium text-[#5A6779]">
                          Classification Confidence
                        </span>
                        <p className="mt-1 font-mono text-lg font-bold text-[#5279C7]">
                          {formatConfidencePercent(
                            resultRecord.confidence,
                            resultRecord.confidenceAvailable
                          )}
                        </p>
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[#E9EDF2]">
                          <div
                            className="h-full rounded-full bg-[#5279C7]"
                            style={{
                              width:
                                resultRecord.confidenceAvailable !== false &&
                                resultRecord.confidence != null
                                  ? `${resultRecord.confidence * 100}%`
                                  : '0%',
                            }}
                          />
                        </div>
                      </div>
                      <div className="rounded-lg border border-[#D5DCE4] bg-white p-3.5">
                        <span className="text-[11px] font-medium text-[#5A6779]">
                          Domain Alignment
                        </span>
                        <p className="mt-1 font-mono text-xs font-semibold text-[#202B3C]">
                          {resultRecord.classifierInDomain === false
                            ? 'Out-of-Domain Notice'
                            : 'WM-811K Wafer-Map'}
                        </p>
                        <p className="mt-0.5 text-[11px] text-[#5A6779]">
                          Use Grad-CAM tab above to inspect attention.
                        </p>
                      </div>
                    </div>

                    {resultRecord.classifierInDomain === false && resultRecord.classifierDomainNote && (
                      <div className="rounded-lg border border-[#EAD3AD] bg-[#FBF5EA] px-3.5 py-2 text-xs text-[#7B5522]">
                        {resultRecord.classifierDomainNote}
                      </div>
                    )}
                  </CardContent>
                </Card>
              )}

              {/* Model 2: Independent PatchCore Anomaly Detection Results */}
              {(resultRecord.inspectionMode === 'anomaly' || Boolean(resultRecord.anomalyStatus)) && (
                <Card>
                  <CardHeader
                    title="PatchCore · Unsupervised Anomaly Detection"
                    subtitle={
                      resultRecord.anomalyArchitecture
                        ? `${resultRecord.anomalyArchitecture}${resultRecord.anomalyModelVersion ? ` · ${resultRecord.anomalyModelVersion}` : ''}`
                        : 'One-class feature memory bank & spatial localization'
                    }
                    action={
                      <Badge
                        variant={
                          resultRecord.anomalyDetected === true
                            ? 'critical'
                            : resultRecord.anomalyDetected === false
                            ? 'secondary'
                            : 'warning'
                        }
                      >
                        {resultRecord.anomalyDetected === true
                          ? 'Abnormal'
                          : resultRecord.anomalyDetected === false
                          ? 'Normal'
                          : 'Uncalibrated'}
                      </Badge>
                    }
                  />
                  <CardContent className="space-y-4">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      <div className="rounded-lg border border-[#D5DCE4] bg-white p-3.5">
                        <span className="text-[11px] font-medium text-[#5A6779]">
                          PatchCore Anomaly Score
                        </span>
                        <p
                          className={cn(
                            'mt-1 font-mono text-lg font-bold',
                            resultRecord.anomalyDetected === true
                              ? 'text-[#D46F78]'
                              : resultRecord.anomalyDetected === false
                              ? 'text-[#54A69A]'
                              : 'text-[#D6A45D]'
                          )}
                        >
                          {resultRecord.anomalyScore.toFixed(4)}
                        </p>
                      </div>
                      <div className="rounded-lg border border-[#D5DCE4] bg-white p-3.5">
                        <span className="text-[11px] font-medium text-[#5A6779]">
                          Calibrated Threshold
                        </span>
                        <p className="mt-1 font-mono text-base font-semibold text-[#202B3C]">
                          {resultRecord.anomalyThreshold != null
                            ? resultRecord.anomalyThreshold.toFixed(4)
                            : 'Uncalibrated'}
                        </p>
                      </div>
                      <div className="rounded-lg border border-[#D5DCE4] bg-white p-3.5">
                        <span className="text-[11px] font-medium text-[#5A6779]">
                          Localized Regions
                        </span>
                        <p className="mt-1 font-mono text-lg font-bold text-[#202B3C]">
                          {resultRecord.defectRegionsCount}
                        </p>
                      </div>
                    </div>

                    <AnomalyScoreGauge
                      score={resultRecord.anomalyScore}
                      threshold={resultRecord.anomalyThreshold}
                      anomalyDetected={resultRecord.anomalyDetected}
                    />

                    {(resultRecord.anomalyInDomain === false ||
                      resultRecord.calibrationAvailable !== undefined) && (
                      <details className="group rounded-lg border border-[#D5DCE4] bg-white px-3.5 py-2.5 text-xs">
                        <summary className="flex cursor-pointer list-none items-center justify-between font-medium text-[#202B3C]">
                          <span>Calibration &amp; Domain Notes</span>
                          <ChevronDown className="h-4 w-4 text-[#5A6779] transition-transform group-open:rotate-180" />
                        </summary>
                        <div className="mt-2.5 space-y-1.5 border-t border-[#D5DCE4] pt-2.5 text-[11px] text-[#5A6779]">
                          <p>
                            Calibration:{' '}
                            <strong className="font-mono text-[#202B3C]">
                              {resultRecord.calibrationAvailable
                                ? `Active (Thr ${resultRecord.anomalyThreshold?.toFixed(4) ?? '—'})`
                                : 'Uncalibrated'}
                            </strong>
                            {resultRecord.inputDomain ? ` · Domain: ${resultRecord.inputDomain}` : ''}
                          </p>
                          {resultRecord.anomalyInDomain === false &&
                            resultRecord.anomalyDomainNote && (
                              <p>{resultRecord.anomalyDomainNote}</p>
                            )}
                        </div>
                      </details>
                    )}
                  </CardContent>
                </Card>
              )}

              {/* Localized Suspicious Regions Table */}
              {resultRecord.regions.length > 0 && (
                <Card>
                  <CardHeader
                    title={`Suspicious Regions (${resultRecord.regions.length})`}
                    subtitle="Contour bounding coordinates"
                  />
                  <div className="overflow-x-auto bg-white">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-[#D5DCE4] bg-[#E9EDF2]/65 text-[11px] font-semibold uppercase text-[#5A6779]">
                        <tr>
                          <th className="px-4 py-2.5">Region</th>
                          <th className="px-4 py-2.5">Box (px)</th>
                          <th className="px-4 py-2.5">Area</th>
                          <th className="px-4 py-2.5">Peak Score</th>
                          <th className="px-4 py-2.5">Severity</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D5DCE4]">
                        {resultRecord.regions.map((r) => (
                          <tr key={r.id} className="hover:bg-[#E9EDF2]/35">
                            <td className="px-4 py-2.5 font-mono font-semibold text-[#202B3C]">
                              {r.id}
                            </td>
                            <td className="px-4 py-2.5 font-mono text-[#5A6779]">
                              ({r.x_px ?? Math.round(r.x * resultRecord.imageWidth)},{' '}
                              {r.y_px ?? Math.round(r.y * resultRecord.imageHeight)}) ·{' '}
                              {r.width_px ?? Math.round(r.width * resultRecord.imageWidth)}×
                              {r.height_px ?? Math.round(r.height * resultRecord.imageHeight)}
                            </td>
                            <td className="px-4 py-2.5 font-mono text-[#202B3C]">
                              {r.area_px ?? '—'} px ({r.area_percent ?? '—'}%)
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

              {/* ResNet18 Probability Chart + Collapsible Technical Pattern Notes */}
              {(resultRecord.classProbabilities.length > 0 || catalogInfo) && (
                <div className="space-y-4">
                  {resultRecord.classProbabilities.length > 0 && (
                    <Card>
                      <CardHeader
                        title="Class Probability Distribution"
                        subtitle="Top spatial wafer-map predictions"
                      />
                      <CardContent>
                        <div className="h-56 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart
                              data={resultRecord.classProbabilities.slice(0, 6).map((p) => ({
                                name: p.category,
                                pct: Number((p.probability * 100).toFixed(2)),
                              }))}
                              layout="vertical"
                              margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                            >
                              <XAxis
                                type="number"
                                domain={[0, 100]}
                                tick={{ fontSize: 11, fill: '#5A6779' }}
                                unit="%"
                              />
                              <YAxis
                                type="category"
                                dataKey="name"
                                width={76}
                                tick={{ fontSize: 11, fill: '#202B3C' }}
                              />
                              <Tooltip
                                formatter={(val: number) => [`${val}%`, 'Probability']}
                                contentStyle={{
                                  borderRadius: '8px',
                                  border: '1px solid #D5DCE4',
                                  backgroundColor: '#F7F8FA',
                                  fontSize: '12px',
                                }}
                              />
                              <Bar dataKey="pct" radius={[0, 4, 4, 0]}>
                                {resultRecord.classProbabilities.slice(0, 6).map((entry, idx) => (
                                  <Cell
                                    key={entry.category}
                                    fill={idx === 0 ? '#5279C7' : '#94A3B8'}
                                  />
                                ))}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </CardContent>
                    </Card>
                  )}

                  {catalogInfo && (
                    <details className="group rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] px-5 py-3.5 shadow-card">
                      <summary className="flex cursor-pointer list-none items-center justify-between text-xs font-semibold text-[#202B3C]">
                        <span>
                          Technical Pattern Reference · {catalogInfo.name} ({catalogInfo.shortCode})
                        </span>
                        <ChevronDown className="h-4 w-4 text-[#5A6779] transition-transform group-open:rotate-180" />
                      </summary>
                      <div className="mt-3 grid grid-cols-1 gap-3 border-t border-[#D5DCE4] pt-3 text-xs md:grid-cols-3">
                        <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                          <p className="font-semibold text-[#202B3C]">Signature</p>
                          <p className="mt-1 leading-relaxed text-[#5A6779]">
                            {catalogInfo.description}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                          <p className="font-semibold text-[#202B3C]">Fab Cause</p>
                          <p className="mt-1 leading-relaxed text-[#5A6779]">
                            {catalogInfo.typicalRootCause}
                          </p>
                        </div>
                        <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                          <div className="flex items-center gap-1.5 font-semibold text-[#202B3C]">
                            <CheckCircle2 className="h-3.5 w-3.5 text-[#54A69A]" />
                            Recommended Action
                          </div>
                          <p className="mt-1 leading-relaxed text-[#5A6779]">
                            {catalogInfo.recommendedAction}
                          </p>
                        </div>
                      </div>
                    </details>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
