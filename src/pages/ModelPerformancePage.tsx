import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Cpu,
  HardDrive,
  Layers,
  RefreshCw,
  Server,
  ShieldAlert,
} from 'lucide-react';
import { useWaferStore } from '@/store/useWaferStore';
import {
  AnomalyModelInfoApiResponse,
  ModelInfoApiResponse,
  MonitoringSummaryApiResponse,
} from '@/types/wafer';
import {
  fetchAnomalyModelInfo,
  fetchModelInfo,
  fetchMonitoringSummary,
} from '@/services/api';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card, CardContent, CardHeader } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { KpiSkeletonGrid } from '@/components/ui/Skeleton';
import { DemoBanner } from '@/components/ui/DemoBanner';

export function ModelPerformancePage() {
  const settings = useWaferStore((s) => s.settings);
  const backendStatus = useWaferStore((s) => s.backendStatus);
  const deviceType = useWaferStore((s) => s.deviceType);

  const [loading, setLoading] = useState(true);
  const [clsInfo, setClsInfo] = useState<ModelInfoApiResponse | null>(null);
  const [anomInfo, setAnomInfo] = useState<AnomalyModelInfoApiResponse | null>(null);
  const [monitoring, setMonitoring] = useState<MonitoringSummaryApiResponse | null>(null);

  const loadOperationalData = useCallback(async () => {
    setLoading(true);
    try {
      const [clsRes, anomRes, monRes] = await Promise.allSettled([
        fetchModelInfo(settings.apiBaseUrl),
        fetchAnomalyModelInfo(settings.apiBaseUrl),
        fetchMonitoringSummary(settings.apiBaseUrl),
      ]);
      setClsInfo(clsRes.status === 'fulfilled' ? clsRes.value : null);
      setAnomInfo(anomRes.status === 'fulfilled' ? anomRes.value : null);
      setMonitoring(monRes.status === 'fulfilled' ? monRes.value : null);
    } finally {
      setLoading(false);
    }
  }, [settings.apiBaseUrl]);

  useEffect(() => {
    void loadOperationalData();
  }, [loadOperationalData]);

  const activeModelCount = [
    clsInfo?.model_loaded,
    anomInfo?.model_loaded,
  ].filter(Boolean).length;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model Registry"
        description="Operational telemetry, input specifications, and runtime availability for all deployed WaferAI inspection engines."
        badge={
          <Badge variant={activeModelCount === 2 ? 'secondary' : 'warning'}>
            {activeModelCount}/2 Models Loaded
          </Badge>
        }
        actions={
          <Button
            variant="outline"
            size="sm"
            onClick={() => void loadOperationalData()}
            disabled={loading}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh Telemetry
          </Button>
        }
      />

      <DemoBanner context="Backend API unreachable — operational model registry requires a running FastAPI server" />

      {/* Runtime Operational Strip */}
      {loading && !monitoring ? (
        <KpiSkeletonGrid count={4} />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <Card className="border-t-2 border-t-[#54A69A] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Service Health</p>
                <p className="mt-2 text-lg font-bold capitalize text-[#202B3C]">
                  {monitoring?.backend_health ??
                    (backendStatus === 'connected' ? 'Online' : 'Offline')}
                </p>
              </div>
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#EEF7F5] text-[#54A69A]">
                <Server className="h-4.5 w-4.5" />
              </div>
            </div>
            <p className="mt-3 text-xs text-[#5A6779]">
              Database: <span className="font-mono font-medium text-[#202B3C]">{monitoring?.database_status ?? '—'}</span>
            </p>
          </Card>

          <Card className="border-t-2 border-t-[#5279C7] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Compute Runtime</p>
                <p className="mt-2 font-mono text-lg font-bold uppercase text-[#202B3C]">
                  {monitoring?.device ?? deviceType}
                </p>
              </div>
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#EEF3FA] text-[#5279C7]">
                <Cpu className="h-4.5 w-4.5" />
              </div>
            </div>
            <p className="mt-3 text-xs text-[#5A6779]">
              Singleton startup initialization active
            </p>
          </Card>

          <Card className="border-t-2 border-t-[#5279C7] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Mean Runtime Latency</p>
                <p className="mt-2 font-mono text-lg font-bold text-[#202B3C] tabular-nums">
                  {monitoring?.average_inference_time_sec != null
                    ? `${monitoring.average_inference_time_sec.toFixed(3)}s`
                    : '—'}
                </p>
              </div>
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#EEF3FA] text-[#5279C7]">
                <Activity className="h-4.5 w-4.5" />
              </div>
            </div>
            <p className="mt-3 text-xs text-[#5A6779]">
              Across {monitoring?.total_inspections ?? 0} logged inspections
            </p>
          </Card>

          <Card className="border-t-2 border-t-[#303E52] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Deployed Engines</p>
                <p className="mt-2 font-mono text-lg font-bold text-[#202B3C] tabular-nums">
                  {activeModelCount} / 2
                </p>
              </div>
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-[#E9EDF2] text-[#202B3C]">
                <HardDrive className="h-4.5 w-4.5" />
              </div>
            </div>
            <p className="mt-3 text-xs text-[#5A6779]">
              Independent pre- &amp; post-processing
            </p>
          </Card>
        </div>
      )}

      {/* Two Deployed Model Cards */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Model 1: ResNet18 */}
        <Card className="flex flex-col">
          <CardHeader
            title="Model 1 · ResNet18"
            subtitle="Supervised Wafer-Map Classification"
            action={
              <Badge variant={clsInfo?.model_loaded ? 'secondary' : 'warning'}>
                {clsInfo?.model_loaded ? 'Ready' : backendStatus === 'disconnected' ? 'Unavailable' : 'Untrained'}
              </Badge>
            }
          />
          <CardContent className="flex-1 space-y-4 text-xs">
            <div className="flex items-center gap-3 rounded-lg border border-[#D5DCE4] bg-white p-3">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#EEF3FA] text-[#5279C7]">
                <Layers className="h-4.5 w-4.5" />
              </div>
              <div className="min-w-0">
                <p className="font-semibold text-[#202B3C]">
                  {clsInfo?.architecture ?? 'resnet18_wm811k_1ch'}
                </p>
                <p className="truncate font-mono text-[11px] text-[#5A6779]">
                  {clsInfo?.checkpoint_path ?? 'best_wafer_model.pth'}
                </p>
              </div>
            </div>

            <dl className="space-y-2.5">
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Model Type</dt>
                <dd className="font-medium text-[#202B3C]">Multi-Class Pattern CNN</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Input Resolution</dt>
                <dd className="font-mono font-semibold text-[#202B3C]">
                  {clsInfo?.input_dimensions?.join('×') ?? '1×64×64'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Classes</dt>
                <dd className="font-mono font-semibold text-[#202B3C]">
                  {clsInfo?.num_classes ?? 9} WM-811K categories
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Explainability</dt>
                <dd className="font-medium text-[#202B3C]">Layer4 Grad-CAM Attention</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Target Domain</dt>
                <dd className="font-mono text-[#202B3C]">wm811k_wafer_map</dd>
              </div>
            </dl>

            <div className="border-t border-[#D5DCE4] pt-3">
              <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[#5A6779]">
                Supported Classes
              </p>
              <div className="flex flex-wrap gap-1.5">
                {(clsInfo?.class_names ?? []).map((cls) => (
                  <span
                    key={cls}
                    className="rounded-md border border-[#D5DCE4] bg-white px-2 py-0.5 font-mono text-[11px] text-[#303E52]"
                  >
                    {cls}
                  </span>
                ))}
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Model 2: PatchCore */}
        <Card className="flex flex-col">
          <CardHeader
            title="Model 2 · PatchCore"
            subtitle="Unsupervised Surface Anomaly Detection"
            action={
              <Badge variant={anomInfo?.model_loaded ? 'secondary' : 'warning'}>
                {anomInfo?.model_loaded ? 'Ready' : backendStatus === 'disconnected' ? 'Unavailable' : 'Untrained'}
              </Badge>
            }
          />
          <CardContent className="flex-1 space-y-4 text-xs">
            <div className="flex items-center gap-3 rounded-lg border border-[#D5DCE4] bg-white p-3">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#EEF7F5] text-[#54A69A]">
                <Activity className="h-4.5 w-4.5" />
              </div>
              <div className="min-w-0">
                <p className="font-semibold text-[#202B3C]">
                  {anomInfo?.architecture ?? 'PatchCore (wide_resnet50_2)'}
                </p>
                <p className="truncate font-mono text-[11px] text-[#5A6779]">
                  {anomInfo?.checkpoint_name ?? 'patchcore_trained.pt'}
                </p>
              </div>
            </div>

            <dl className="space-y-2.5">
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Model Type</dt>
                <dd className="font-medium text-[#202B3C]">One-Class Memory Bank k-NN</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Input Resolution</dt>
                <dd className="font-mono font-semibold text-[#202B3C]">
                  {anomInfo?.input_dimensions?.join('×') ?? '3×512×512'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Memory Bank</dt>
                <dd className="font-mono font-semibold text-[#202B3C]">
                  {anomInfo?.memory_bank_size
                    ? `${anomInfo.memory_bank_size.toLocaleString()} × ${anomInfo.embedding_dimension ?? 1536}`
                    : '—'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Feature Layers</dt>
                <dd className="font-mono text-[#202B3C]">
                  {anomInfo?.layers?.join(' + ') ?? 'layer2 + layer3'} (k={anomInfo?.num_neighbors ?? 9})
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Operating Threshold</dt>
                <dd className="font-mono text-[#202B3C]">
                  {anomInfo?.calibrated_threshold != null
                    ? `${anomInfo.calibrated_threshold.toFixed(4)} (${anomInfo.scores_normalized ? 'norm' : 'raw'})`
                    : 'Uncalibrated'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#5A6779]">Target Domain</dt>
                <dd className="font-mono text-[#202B3C]">semiconductor_microscopy</dd>
              </div>
            </dl>

            <div className="rounded-lg border border-[#D5DCE4] bg-white p-2.5 text-[11px] text-[#5A6779]">
              <div className="flex items-center gap-1.5 font-semibold text-[#202B3C]">
                {anomInfo?.calibration_available ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-[#54A69A]" />
                ) : (
                  <ShieldAlert className="h-3.5 w-3.5 text-[#D6A45D]" />
                )}
                <span>
                  {anomInfo?.calibration_available
                    ? 'Threshold Calibration Active'
                    : 'Threshold Uncalibrated'}
                </span>
              </div>
              <p className="mt-1">
                Normal reference bank trained on{' '}
                <span className="font-mono font-medium text-[#202B3C]">
                  {anomInfo?.training_samples_count?.toLocaleString() ?? '—'}
                </span>{' '}
                defect-free images. Emits raw anomaly distance score and spatial contour localization.
              </p>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
