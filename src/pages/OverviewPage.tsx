import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Activity,
  AlertOctagon,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  RefreshCw,
  Scan,
  ScanSearch,
  Server,
  ShieldAlert,
  Target,
} from 'lucide-react';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  Legend,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { useWaferStore } from '@/store/useWaferStore';
import { DEFECT_CATALOG, DEFECT_CATEGORIES, isNominalWaferClass } from '@/data/waferCatalog';
import { MonitoringSummaryApiResponse } from '@/types/wafer';
import { fetchMonitoringSummary } from '@/services/api';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card, CardContent, CardHeader } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge, StatusBadge } from '@/components/ui/Badge';
import { EmptyState } from '@/components/ui/EmptyState';
import { KpiSkeletonGrid, Skeleton } from '@/components/ui/Skeleton';
import { formatDateTime } from '@/utils/formatters';
import { cn } from '@/utils/cn';

type EngineHealthStatus = 'Ready' | 'Loading' | 'Unavailable' | 'Error';

function resolveEngineStatus(
  backendStatus: string,
  loaded: boolean,
  trainingStatus: string
): EngineHealthStatus {
  if (backendStatus === 'checking') return 'Loading';
  if (backendStatus === 'disconnected') return 'Error';
  if (loaded) return 'Ready';
  if (trainingStatus === 'error') return 'Error';
  return 'Unavailable';
}

function engineBadgeVariant(status: EngineHealthStatus) {
  if (status === 'Ready') return 'secondary' as const;
  if (status === 'Loading') return 'outline' as const;
  if (status === 'Error') return 'critical' as const;
  return 'warning' as const;
}

function engineDotColor(status: EngineHealthStatus) {
  if (status === 'Ready') return 'bg-[#54A69A]';
  if (status === 'Loading') return 'bg-[#5279C7] animate-pulse';
  if (status === 'Error') return 'bg-[#D46F78]';
  return 'bg-[#D6A45D]';
}

function getModelLabel(mode?: string): string {
  if (mode === 'anomaly') return 'PatchCore';
  if (mode === 'complete') return 'Combined AI';
  return 'ResNet18';
}

export function OverviewPage() {
  const navigate = useNavigate();
  const settings = useWaferStore((s) => s.settings);
  const history = useWaferStore((s) => s.history);
  const historyLoading = useWaferStore((s) => s.historyLoading);
  const backendStatus = useWaferStore((s) => s.backendStatus);
  const backendLatencyMs = useWaferStore((s) => s.backendLatencyMs);
  const modelLoaded = useWaferStore((s) => s.modelLoaded);
  const trainingStatus = useWaferStore((s) => s.trainingStatus);
  const anomalyModelLoaded = useWaferStore((s) => s.anomalyModelLoaded);
  const anomalyTrainingStatus = useWaferStore((s) => s.anomalyTrainingStatus);
  const deviceType = useWaferStore((s) => s.deviceType);
  const setReopenedInspection = useWaferStore((s) => s.setReopenedInspection);
  const refreshBackendStatus = useWaferStore((s) => s.refreshBackendStatus);

  const [monitoring, setMonitoring] = useState<MonitoringSummaryApiResponse | null>(null);
  const [monitoringLoading, setMonitoringLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setMonitoringLoading(true);
    fetchMonitoringSummary(settings.apiBaseUrl)
      .then((res) => {
        if (active) setMonitoring(res);
      })
      .catch(() => {
        if (active) setMonitoring(null);
      })
      .finally(() => {
        if (active) setMonitoringLoading(false);
      });
    return () => {
      active = false;
    };
  }, [settings.apiBaseUrl, history.length]);

  const resnetStatus = resolveEngineStatus(backendStatus, modelLoaded, trainingStatus);
  const patchcoreStatus = resolveEngineStatus(
    backendStatus,
    anomalyModelLoaded,
    anomalyTrainingStatus
  );

  const metrics = useMemo(() => {
    const total = history.length;
    const defective = history.filter(
      (h) =>
        !isNominalWaferClass(h.predictedClass) &&
        h.predictedClass !== 'Uncalibrated' &&
        !(h.predictedClass === 'Unclassified' && h.anomalyDetected == null)
    ).length;
    const anomalyAlerts = history.filter(
      (h) =>
        h.anomalyDetected === true ||
        h.anomalyStatus === 'Anomaly Detected' ||
        h.anomalyStatus === 'Critical Anomaly' ||
        h.unifiedStatus === 'Potential Unknown Anomaly'
    ).length;
    const anomalyEvaluated = history.filter(
      (h) => h.inspectionMode === 'anomaly' || h.anomalyStatus != null
    ).length;
    const passed = history.filter((h) => h.status === 'Passed').length;
    const confRecords = history.filter(
      (item) =>
        item.confidenceAvailable !== false &&
        item.confidence != null &&
        Number.isFinite(item.confidence) &&
        item.inspectionMode !== 'anomaly'
    );
    const avgConf =
      confRecords.length > 0
        ? (confRecords.reduce((acc, item) => acc + (item.confidence ?? 0), 0) /
            confRecords.length) *
          100
        : null;
    const avgLatency =
      total > 0
        ? history.reduce((acc, item) => acc + item.processingTime, 0) / total
        : monitoring?.average_inference_time_sec ?? 0;

    return {
      total,
      defective,
      anomalyAlerts,
      anomalyEvaluated,
      passed,
      defectRate: total > 0 ? Number(((defective / total) * 100).toFixed(1)) : 0,
      anomalyRate:
        anomalyEvaluated > 0 ? Number(((anomalyAlerts / anomalyEvaluated) * 100).toFixed(1)) : 0,
      successRate: total > 0 ? ((passed / total) * 100).toFixed(1) : null,
      avgConfidence: avgConf != null ? avgConf.toFixed(1) : null,
      avgLatency: avgLatency.toFixed(3),
    };
  }, [history, monitoring]);

  const activityTrend = useMemo(() => {
    const map = new Map<
      string,
      { date: string; total: number; defective: number; anomalies: number }
    >();
    [...history].reverse().forEach((r) => {
      const day = new Date(r.timestamp).toLocaleDateString('en-US', {
        month: 'short',
        day: '2-digit',
      });
      const cur = map.get(day) ?? { date: day, total: 0, defective: 0, anomalies: 0 };
      cur.total += 1;
      if (r.anomalyDetected === true || r.unifiedStatus === 'Potential Unknown Anomaly') {
        cur.anomalies += 1;
      } else if (!isNominalWaferClass(r.predictedClass) && r.predictedClass !== 'Uncalibrated') {
        cur.defective += 1;
      }
      map.set(day, cur);
    });
    return Array.from(map.values());
  }, [history]);

  const dailyDeltaSummary = useMemo(() => {
    if (activityTrend.length < 2) return null;
    const latest = activityTrend[activityTrend.length - 1];
    const previous = activityTrend[activityTrend.length - 2];
    const diff = latest.total - previous.total;
    return `${diff >= 0 ? '+' : ''}${diff} vs ${previous.date}`;
  }, [activityTrend]);

  const modelUsageData = useMemo(() => {
    const specs = [
      { id: 'classification', name: 'ResNet18', color: '#54A69A' },
      { id: 'anomaly', name: 'PatchCore', color: '#D6A45D' },
      { id: 'complete', name: 'Combined AI', color: '#303E52' },
    ];
    const total = history.length;
    return specs
      .map((s) => {
        const count = history.filter((h) => (h.inspectionMode ?? 'classification') === s.id).length;
        return {
          name: s.name,
          count,
          pct: total > 0 ? Number(((count / total) * 100).toFixed(1)) : 0,
          color: s.color,
        };
      })
      .filter((s) => s.count > 0);
  }, [history]);

  const classificationDistributionData = useMemo(() => {
    const clsRecords = history.filter(
      (h) =>
        (h.inspectionMode === 'classification' || h.inspectionMode === 'complete' || !h.inspectionMode) &&
        h.predictedClass !== 'Unclassified' &&
        h.predictedClass !== 'Uncalibrated'
    );
    if (clsRecords.length === 0) return [];
    return DEFECT_CATEGORIES.map((cat) => ({
      name: cat,
      count: clsRecords.filter((h) =>
        cat === 'None' ? isNominalWaferClass(h.predictedClass) : h.predictedClass === cat
      ).length,
      color: DEFECT_CATALOG[cat].color,
    }));
  }, [history]);

  const latestInspections = history.slice(0, 7);

  const telemetryBadge =
    backendStatus === 'connected'
      ? { label: 'Live Telemetry Active', variant: 'secondary' as const, dot: 'bg-[#54A69A]' }
      : backendStatus === 'checking'
      ? { label: 'Syncing Telemetry...', variant: 'outline' as const, dot: 'bg-[#5279C7] animate-pulse' }
      : backendStatus === 'untrained'
      ? { label: 'API Online · Model Pending', variant: 'warning' as const, dot: 'bg-[#D6A45D]' }
      : { label: 'Backend Offline', variant: 'critical' as const, dot: 'bg-[#D46F78]' };

  const modelRegistryCards = [
    {
      name: 'ResNet18',
      category: 'Supervised Classification',
      architecture: 'Multi-class wafer-map CNN',
      description: 'Classifies discrete wafer defect patterns with explainable attention.',
      capabilities: [
        '9 defect categories',
        'Classification confidence',
        'Grad-CAM visualization',
      ],
      icon: Layers,
      accentBg: 'bg-[#EEF3FA] text-[#5279C7] group-hover:bg-[#5279C7] group-hover:text-white',
      status: resnetStatus,
      target: '/inspection',
    },
    {
      name: 'PatchCore',
      category: 'Unsupervised Anomaly Detection',
      architecture: 'One-class feature memory bank',
      description: 'Scores semiconductor microscopy surfaces and localizes unusual regions.',
      capabilities: [
        'Normal vs anomalous prediction',
        'Anomaly score & heatmap',
        'Spatial region localization',
      ],
      icon: Target,
      accentBg: 'bg-[#EEF7F5] text-[#54A69A] group-hover:bg-[#54A69A] group-hover:text-white',
      status: patchcoreStatus,
      target: '/anomaly',
    },
  ];

  return (
    <div className="space-y-6">
      {/* 1. Command Center Header */}
      <PageHeader
        title="Fab Inspection Overview"
        description="Real-time operational intelligence across ResNet18 defect classification and PatchCore anomaly detection."
        badge={
          <Badge variant={telemetryBadge.variant}>
            <span className={cn('h-1.5 w-1.5 rounded-full', telemetryBadge.dot)} />
            {telemetryBadge.label}
          </Badge>
        }
        actions={
          <>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void refreshBackendStatus()}
              disabled={backendStatus === 'checking'}
            >
              <RefreshCw
                className={cn('h-3.5 w-3.5', backendStatus === 'checking' && 'animate-spin')}
              />
              Sync
            </Button>
            <Button variant="outline" size="sm" onClick={() => navigate('/models')}>
              <Layers className="h-3.5 w-3.5" />
              Model Registry
            </Button>
            <Button variant="primary" size="sm" onClick={() => navigate('/inspection')}>
              <ScanSearch className="h-3.5 w-3.5" />
              New Wafer Inspection
            </Button>
          </>
        }
      />

      {/* 2. Four Premium KPI Cards */}
      {historyLoading && history.length === 0 ? (
        <KpiSkeletonGrid count={4} />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {/* Card 1: Total Inspections */}
          <Card className="border-t-2 border-t-[#5279C7] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Total Inspections</p>
                <p className="mt-2 font-mono text-3xl font-bold tracking-tight text-[#202B3C] tabular-nums">
                  {metrics.total.toLocaleString()}
                </p>
              </div>
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EEF3FA] text-[#5279C7]">
                <Cpu className="h-5 w-5" />
              </div>
            </div>
            <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[#5A6779]">
              <span>
                Mean runtime{' '}
                <strong className="font-mono text-[#202B3C]">
                  {metrics.total > 0 ? `${metrics.avgLatency}s` : '—'}
                </strong>
              </span>
              {dailyDeltaSummary && (
                <span className="rounded bg-[#EEF3FA] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#5279C7]">
                  {dailyDeltaSummary}
                </span>
              )}
            </div>
          </Card>

          {/* Card 2: Normal Wafers */}
          <Card className="border-t-2 border-t-[#54A69A] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Normal Wafers</p>
                <p className="mt-2 font-mono text-3xl font-bold tracking-tight text-[#3E857B] tabular-nums">
                  {metrics.passed.toLocaleString()}
                </p>
              </div>
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EEF7F5] text-[#54A69A]">
                <CheckCircle2 className="h-5 w-5" />
              </div>
            </div>
            <div className="mt-3.5 flex items-center justify-between text-xs text-[#5A6779]">
              <span>
                Pass rate{' '}
                <strong className="font-mono text-[#3E857B]">
                  {metrics.successRate != null ? `${metrics.successRate}%` : '—'}
                </strong>
              </span>
              <span className="font-mono font-semibold text-[#5279C7]">
                {metrics.avgConfidence != null ? `${metrics.avgConfidence}% avg conf` : 'N/A'}
              </span>
            </div>
          </Card>

          {/* Card 3: Defective Wafers */}
          <Card className="border-t-2 border-t-[#D46F78] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Defective Wafers</p>
                <p className="mt-2 font-mono text-3xl font-bold tracking-tight text-[#B24C56] tabular-nums">
                  {metrics.defective.toLocaleString()}
                </p>
              </div>
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#FBEFF0] text-[#D46F78]">
                <AlertOctagon className="h-5 w-5" />
              </div>
            </div>
            <div className="mt-3 space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#5A6779]">Share of inspections</span>
                <span className="font-mono font-semibold text-[#B24C56]">{metrics.defectRate}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#E9EDF2]">
                <div
                  className="h-full rounded-full bg-[#D46F78] transition-all duration-300"
                  style={{ width: `${Math.min(100, metrics.defectRate)}%` }}
                />
              </div>
            </div>
          </Card>

          {/* Card 4: Anomaly Detections */}
          <Card className="border-t-2 border-t-[#D6A45D] p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-[#5A6779]">Anomaly Detections</p>
                <p className="mt-2 font-mono text-3xl font-bold tracking-tight text-[#9A6F32] tabular-nums">
                  {metrics.anomalyAlerts.toLocaleString()}
                </p>
              </div>
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#FBF5EA] text-[#D6A45D]">
                <ShieldAlert className="h-5 w-5" />
              </div>
            </div>
            <div className="mt-3 space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#5A6779]">
                  PatchCore ({metrics.anomalyEvaluated} scored)
                </span>
                <span className="font-mono font-semibold text-[#9A6F32]">
                  {metrics.anomalyRate}%
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#E9EDF2]">
                <div
                  className="h-full rounded-full bg-[#D6A45D] transition-all duration-300"
                  style={{ width: `${Math.min(100, metrics.anomalyRate)}%` }}
                />
              </div>
            </div>
          </Card>
        </div>
      )}

      {/* 3. Two Integrated AI Model Overview Cards */}
      <section aria-labelledby="command-models-heading" className="space-y-3">
        <div className="flex items-center justify-between">
          <h2
            id="command-models-heading"
            className="text-xs font-semibold uppercase tracking-[0.08em] text-[#5A6779]"
          >
            Deployed AI Inspection Engines
          </h2>
          <button
            type="button"
            onClick={() => navigate('/models')}
            className="inline-flex items-center gap-1 text-xs font-medium text-[#5279C7] hover:underline"
          >
            Engine Details <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {modelRegistryCards.map((eng) => {
            const Icon = eng.icon;
            return (
              <button
                key={eng.name}
                type="button"
                onClick={() => navigate(eng.target)}
                className="group flex flex-col justify-between rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] p-5 text-left shadow-card transition-all duration-150 hover:border-[#B6C2D1] hover:bg-white hover:shadow-card-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-[#5279C7]/30"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <div
                      className={cn(
                        'flex h-11 w-11 shrink-0 items-center justify-center rounded-xl transition-colors',
                        eng.accentBg
                      )}
                    >
                      <Icon className="h-5 w-5" />
                    </div>
                    <div>
                      <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#5A6779]">
                        {eng.category}
                      </p>
                      <h3 className="text-base font-semibold text-[#202B3C]">{eng.name}</h3>
                    </div>
                  </div>
                  <Badge variant={engineBadgeVariant(eng.status)}>
                    <span className={cn('h-1.5 w-1.5 rounded-full', engineDotColor(eng.status))} />
                    {eng.status}
                  </Badge>
                </div>

                <p className="mt-3 text-xs leading-relaxed text-[#5A6779]">{eng.description}</p>

                <div className="mt-3 flex flex-wrap gap-1.5">
                  {eng.capabilities.map((cap) => (
                    <span
                      key={cap}
                      className="rounded-md border border-[#D5DCE4] bg-white px-2 py-0.5 text-[11px] font-medium text-[#303E52]"
                    >
                      {cap}
                    </span>
                  ))}
                </div>

                <div className="mt-4 flex items-center justify-between border-t border-[#E9EDF2] pt-3 text-xs">
                  <span className="font-medium text-[#303E52]">{eng.architecture}</span>
                  <span className="ml-2 shrink-0 rounded bg-[#E9EDF2] px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-[#303E52]">
                    {deviceType}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* 4. Main Analytics Charts (Line + Donut) */}
      {history.length === 0 ? (
        <EmptyState
          icon={<Scan className="h-6 w-6" />}
          title="No Inspection Activity Recorded Yet"
          description="Run an inspection with ResNet18 or PatchCore to populate live operational trends and model distribution telemetry."
          action={
            <Button variant="primary" size="sm" onClick={() => navigate('/inspection')}>
              Launch Wafer Inspection
            </Button>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Chart A: Inspection Activity Over Time */}
          <Card className="lg:col-span-7">
            <CardHeader
              title="Inspection Activity Over Time"
              subtitle="Daily throughput vs defects detected and anomaly alerts"
            />
            <CardContent>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={activityTrend}
                    margin={{ top: 10, right: 16, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#D5DCE4" vertical={false} />
                    <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#5A6779' }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#5A6779' }} />
                    <Tooltip
                      contentStyle={{
                        borderRadius: '10px',
                        border: '1px solid #D5DCE4',
                        backgroundColor: '#F7F8FA',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
                    <Line
                      type="monotone"
                      dataKey="total"
                      name="Daily Throughput"
                      stroke="#5279C7"
                      strokeWidth={2.5}
                      dot={{ r: 3.5, fill: '#5279C7' }}
                      activeDot={{ r: 5 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="defective"
                      name="Defects Detected"
                      stroke="#D46F78"
                      strokeWidth={2.5}
                      dot={{ r: 3.5, fill: '#D46F78' }}
                      activeDot={{ r: 5 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="anomalies"
                      name="Anomaly Alerts"
                      stroke="#D6A45D"
                      strokeWidth={2.5}
                      dot={{ r: 3.5, fill: '#D6A45D' }}
                      activeDot={{ r: 5 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>

          {/* Chart B: Model Usage Distribution Donut */}
          <Card className="lg:col-span-5">
            <CardHeader
              title="Model Usage Distribution"
              subtitle="Share of persisted inspections by engine"
            />
            <CardContent className="flex flex-col justify-between">
              <div className="relative h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={modelUsageData}
                      dataKey="count"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={58}
                      outerRadius={86}
                      paddingAngle={3}
                    >
                      {modelUsageData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      formatter={(value: number, name: string) => [`${value} runs`, name]}
                      contentStyle={{
                        borderRadius: '10px',
                        border: '1px solid #D5DCE4',
                        backgroundColor: '#F7F8FA',
                        fontSize: '12px',
                      }}
                    />
                  </PieChart>
                </ResponsiveContainer>
                <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
                  <span className="font-mono text-2xl font-bold text-[#202B3C] tabular-nums">
                    {metrics.total}
                  </span>
                  <span className="text-[11px] font-medium text-[#5A6779]">Logged Runs</span>
                </div>
              </div>

              <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-3">
                {modelUsageData.map((item) => (
                  <div
                    key={item.name}
                    className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white px-3 py-1.5 text-xs"
                  >
                    <span className="flex items-center gap-2 font-medium text-[#202B3C]">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: item.color }}
                      />
                      {item.name}
                    </span>
                    <span className="font-mono font-semibold text-[#5A6779]">
                      {item.pct}% ({item.count})
                    </span>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* 5. Recent Inspection Activity */}
      <Card>
        <CardHeader
          title="Recent Inspection Activity"
          subtitle="Latest persisted semiconductor wafer inspections"
          action={
            <Button variant="outline" size="sm" onClick={() => navigate('/history')}>
              View All Inspections
            </Button>
          }
        />
        {latestInspections.length === 0 ? (
          <div className="px-6 py-10 text-center text-xs text-[#5A6779]">
            No recent inspections logged yet.
          </div>
        ) : (
          <div className="overflow-x-auto bg-white">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#D5DCE4] bg-[#E9EDF2]/65 text-[11px] font-semibold uppercase tracking-wider text-[#5A6779]">
                <tr>
                  <th className="px-4 py-3">Wafer ID</th>
                  <th className="px-4 py-3">Lot ID</th>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3">Inspection Result</th>
                  <th className="px-4 py-3">Defect Classification</th>
                  <th className="px-4 py-3">Timestamp</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#D5DCE4]">
                {latestInspections.map((item) => {
                  const inspectionResultLabel =
                    item.unifiedStatus ??
                    (item.inspectionMode === 'anomaly'
                      ? item.anomalyStatus ?? 'Scored'
                      : item.status);
                  const defectClassLabel =
                    item.inspectionMode === 'anomaly'
                      ? item.anomalyDetected === true
                        ? 'Surface Anomaly'
                        : item.anomalyDetected === false
                        ? 'Normal Surface'
                        : 'Uncalibrated'
                      : item.predictedClass;
                  return (
                    <tr key={item.id} className="transition-colors hover:bg-[#E9EDF2]/35">
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2.5">
                          <img
                            src={item.thumbnailDataUrl}
                            alt={item.waferId}
                            className="h-8 w-8 shrink-0 rounded-md border border-[#D5DCE4] bg-[#202B3C] object-cover"
                          />
                          <div className="min-w-0">
                            <p className="font-mono font-semibold text-[#202B3C]">
                              {item.waferId}
                            </p>
                            <p className="max-w-[140px] truncate text-[11px] text-[#5A6779]">
                              {item.fileName}
                            </p>
                          </div>
                        </div>
                      </td>
                      <td className="px-4 py-3 font-mono text-[#5A6779]">{item.lotId}</td>
                      <td className="px-4 py-3">
                        <Badge variant="outline">{getModelLabel(item.inspectionMode)}</Badge>
                      </td>
                      <td className="px-4 py-3 font-medium text-[#202B3C]">
                        {inspectionResultLabel}
                      </td>
                      <td className="px-4 py-3 font-medium text-[#303E52]">{defectClassLabel}</td>
                      <td className="px-4 py-3 text-[#5A6779]">{formatDateTime(item.timestamp)}</td>
                      <td className="px-4 py-3">
                        <StatusBadge status={item.status} />
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => {
                            setReopenedInspection(item);
                            navigate('/inspection');
                          }}
                          className="font-medium text-[#5279C7] hover:underline"
                        >
                          View Details
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {/* 6. Defect Distribution + System Health */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Defect Distribution across 9 ResNet18 classes */}
        <Card className="lg:col-span-7">
          <CardHeader
            title="Defect Distribution"
            subtitle="ResNet18 wafer-map classification counts across 9 categories"
            action={
              <Button variant="ghost" size="sm" onClick={() => navigate('/analytics')}>
                Full Analytics <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            }
          />
          <CardContent>
            {classificationDistributionData.length === 0 ? (
              <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-[#D5DCE4] bg-white p-6 text-center text-xs text-[#5A6779]">
                No supervised ResNet18 classification records stored yet. Run a classification inspection to view category counts.
              </div>
            ) : (
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={classificationDistributionData}
                    layout="vertical"
                    margin={{ top: 4, right: 20, left: 12, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#D5DCE4" horizontal={false} />
                    <XAxis allowDecimals={false} type="number" tick={{ fontSize: 11, fill: '#5A6779' }} />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={74}
                      tick={{ fontSize: 11, fill: '#202B3C' }}
                    />
                    <Tooltip
                      contentStyle={{
                        borderRadius: '10px',
                        border: '1px solid #D5DCE4',
                        backgroundColor: '#F7F8FA',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="count" name="Inspections" radius={[0, 4, 4, 0]}>
                      {classificationDistributionData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </CardContent>
        </Card>

        {/* System Health */}
        <Card className="lg:col-span-5">
          <CardHeader
            title="System Health"
            subtitle="Live FastAPI, database, and model availability"
            action={
              <Badge variant={telemetryBadge.variant}>
                <Activity className="h-3 w-3" />
                {monitoring?.backend_health ?? (backendStatus === 'connected' ? 'ok' : backendStatus)}
              </Badge>
            }
          />
          <CardContent className="space-y-3 text-xs">
            {monitoringLoading && !monitoring ? (
              <div className="space-y-2.5">
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
                <Skeleton className="h-8 w-full" />
              </div>
            ) : (
              <dl className="divide-y divide-[#E9EDF2] rounded-xl border border-[#D5DCE4] bg-white px-4">
                <div className="flex items-center justify-between py-2.5">
                  <dt className="flex items-center gap-2 text-[#5A6779]">
                    <Server className="h-3.5 w-3.5 text-[#5279C7]" />
                    Backend Connectivity
                  </dt>
                  <dd className="flex items-center gap-2 font-mono font-semibold text-[#202B3C]">
                    <span
                      className={cn(
                        'h-2 w-2 rounded-full',
                        backendStatus === 'connected'
                          ? 'bg-[#54A69A]'
                          : backendStatus === 'checking'
                          ? 'bg-[#5279C7]'
                          : 'bg-[#D46F78]'
                      )}
                    />
                    {backendStatus === 'connected'
                      ? `Online${backendLatencyMs != null ? ` (${backendLatencyMs}ms)` : ''}`
                      : backendStatus === 'checking'
                      ? 'Checking'
                      : 'Offline'}
                  </dd>
                </div>

                <div className="flex items-center justify-between py-2.5">
                  <dt className="flex items-center gap-2 text-[#5A6779]">
                    <Database className="h-3.5 w-3.5 text-[#54A69A]" />
                    Database Connectivity
                  </dt>
                  <dd className="font-mono font-semibold capitalize text-[#202B3C]">
                    {monitoring?.database_status ?? (backendStatus === 'connected' ? 'connected' : '—')}
                  </dd>
                </div>

                <div className="flex items-center justify-between py-2.5">
                  <dt className="text-[#5A6779]">ResNet18 Classifier</dt>
                  <dd>
                    <Badge variant={engineBadgeVariant(resnetStatus)}>{resnetStatus}</Badge>
                  </dd>
                </div>

                <div className="flex items-center justify-between py-2.5">
                  <dt className="text-[#5A6779]">PatchCore Anomaly</dt>
                  <dd>
                    <Badge variant={engineBadgeVariant(patchcoreStatus)}>{patchcoreStatus}</Badge>
                  </dd>
                </div>

                <div className="flex items-center justify-between py-2.5">
                  <dt className="text-[#5A6779]">Inference Device</dt>
                  <dd className="font-mono font-semibold uppercase text-[#202B3C]">
                    {monitoring?.device ?? deviceType}
                  </dd>
                </div>

                <div className="flex items-center justify-between py-2.5">
                  <dt className="text-[#5A6779]">API Health</dt>
                  <dd className="font-mono font-semibold uppercase text-[#3E857B]">
                    {monitoring?.backend_health ?? (backendStatus === 'connected' ? 'OK' : backendStatus)}
                  </dd>
                </div>
              </dl>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
