import { useMemo, useState } from 'react';
import { BarChart3, Download, Filter } from 'lucide-react';
import {
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts';
import { DEFECT_CATALOG, DEFECT_CATEGORIES, isNominalWaferClass } from '@/data/waferCatalog';
import { DefectCategory } from '@/types/wafer';
import { Card, CardContent, CardHeader } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import { DemoBanner } from '@/components/ui/DemoBanner';
import { PageHeader } from '@/components/ui/PageHeader';
import { EmptyState } from '@/components/ui/EmptyState';
import { exportToCsv, formatConfidencePercent } from '@/utils/formatters';
import { useWaferStore } from '@/store/useWaferStore';

type DateFilter = 'all' | '24h' | '7d' | '30d';

export function DefectAnalyticsPage() {
  const history = useWaferStore((s) => s.history);
  const pushToast = useWaferStore((s) => s.pushToast);

  const [dateFilter, setDateFilter] = useState<DateFilter>('all');
  const [categoryFilter, setCategoryFilter] = useState<'All' | DefectCategory>('All');

  const filteredRecords = useMemo(() => {
    const now = Date.now();
    const cutoffMs =
      dateFilter === '24h'
        ? 24 * 3600 * 1000
        : dateFilter === '7d'
        ? 7 * 24 * 3600 * 1000
        : dateFilter === '30d'
        ? 30 * 24 * 3600 * 1000
        : Infinity;

    return history.filter((r) => {
      if (categoryFilter !== 'All' && r.predictedClass !== categoryFilter) return false;
      if (cutoffMs !== Infinity) {
        const ts = new Date(r.timestamp).getTime();
        if (Number.isFinite(ts) && now - ts > cutoffMs) return false;
      }
      return true;
    });
  }, [history, dateFilter, categoryFilter]);

  const knownDefectDist = useMemo(() => {
    return DEFECT_CATEGORIES.map((cat) => ({
      category: cat,
      count: filteredRecords.filter((r) => r.predictedClass === cat).length,
      color: DEFECT_CATALOG[cat].color,
    })).filter((d) => d.count > 0);
  }, [filteredRecords]);

  const normalVsAnomalous = useMemo(() => {
    const normal = filteredRecords.filter(
      (r) =>
        r.unifiedStatus === 'Normal' ||
        (!r.unifiedStatus &&
          isNominalWaferClass(r.predictedClass) &&
          (!r.anomalyStatus || r.anomalyStatus === 'Normal'))
    ).length;
    const knownDefect = filteredRecords.filter(
      (r) =>
        r.unifiedStatus === 'Known Defect Detected' ||
        (!r.unifiedStatus && !isNominalWaferClass(r.predictedClass) && r.predictedClass !== 'Unclassified')
    ).length;
    const unknownAnom = filteredRecords.filter(
      (r) => r.unifiedStatus === 'Potential Unknown Anomaly' || r.predictedClass === 'Unclassified'
    ).length;
    const manualReview = Math.max(0, filteredRecords.length - normal - knownDefect - unknownAnom);

    return [
      { name: 'Normal', count: normal, color: '#54A69A' },
      { name: 'Known Defect', count: knownDefect, color: '#D46F78' },
      { name: 'Unknown Anomaly', count: unknownAnom, color: '#D6A45D' },
      { name: 'Manual Review', count: manualReview, color: '#5279C7' },
    ];
  }, [filteredRecords]);

  const dailyTrend = useMemo(() => {
    const map = new Map<
      string,
      { date: string; total: number; normal: number; unknownAnomaly: number; knownDefect: number }
    >();
    [...filteredRecords].reverse().forEach((r) => {
      const day = new Date(r.timestamp).toLocaleDateString('en-US', {
        month: 'short',
        day: '2-digit',
      });
      const cur = map.get(day) ?? {
        date: day,
        total: 0,
        normal: 0,
        unknownAnomaly: 0,
        knownDefect: 0,
      };
      cur.total += 1;
      if (r.unifiedStatus === 'Potential Unknown Anomaly' || r.predictedClass === 'Unclassified') {
        cur.unknownAnomaly += 1;
      } else if (isNominalWaferClass(r.predictedClass)) {
        cur.normal += 1;
      } else {
        cur.knownDefect += 1;
      }
      map.set(day, cur);
    });
    return Array.from(map.values());
  }, [filteredRecords]);

  const anomalyScoreHist = useMemo(() => {
    const buckets = [
      { bucket: '< 65 (Normal)', min: -Infinity, max: 65, count: 0 },
      { bucket: '65–75.8 (Near Thr)', min: 65, max: 75.8257, count: 0 },
      { bucket: '75.8–85 (Above Thr)', min: 75.8257, max: 85, count: 0 },
      { bucket: '85+ (High)', min: 85, max: Infinity, count: 0 },
    ];
    filteredRecords.forEach((r) => {
      if (r.anomalyStatus || r.inspectionMode === 'anomaly' || r.inspectionMode === 'complete') {
        const s = r.rawAnomalyScore ?? r.anomalyScore ?? 0;
        const b = buckets.find((x) => s >= x.min && s < x.max);
        if (b) b.count += 1;
      }
    });
    return buckets;
  }, [filteredRecords]);

  const modelWiseStats = useMemo(() => {
    const specs = [
      { id: 'complete', label: 'Combined AI', color: '#303E52' },
      { id: 'classification', label: 'ResNet18', color: '#54A69A' },
      { id: 'anomaly', label: 'PatchCore', color: '#D6A45D' },
    ];
    return specs.map((s) => {
      const items = filteredRecords.filter((r) => (r.inspectionMode ?? 'classification') === s.id);
      return {
        model: s.label,
        count: items.length,
        color: s.color,
      };
    });
  }, [filteredRecords]);

  const anomalySeverityDist = useMemo(() => {
    const tiers = [
      { name: 'Low', count: 0, color: '#54A69A' },
      { name: 'Medium', count: 0, color: '#D6A45D' },
      { name: 'High', count: 0, color: '#D46F78' },
      { name: 'Critical', count: 0, color: '#B24C56' },
    ];
    filteredRecords.forEach((r) => {
      const sev = r.anomalySeverity ?? r.severity;
      const t = tiers.find((x) => x.name === sev);
      if (t) t.count += 1;
    });
    return tiers;
  }, [filteredRecords]);

  const flaggedZoneFrequency = useMemo(() => {
    const zones: Record<string, number> = {
      Center: 0,
      'Top Edge': 0,
      'Bottom Edge': 0,
      'Left Edge': 0,
      'Right Edge': 0,
      'Interior Quadrant': 0,
    };
    filteredRecords.forEach((r) => {
      r.regions.forEach((reg) => {
        const cx = reg.centroid_x ?? reg.x + reg.width / 2;
        const cy = reg.centroid_y ?? reg.y + reg.height / 2;
        const dist = Math.hypot(cx - 0.5, cy - 0.5);
        if (dist < 0.18) {
          zones.Center += 1;
        } else if (cy < 0.2) {
          zones['Top Edge'] += 1;
        } else if (cy > 0.8) {
          zones['Bottom Edge'] += 1;
        } else if (cx < 0.2) {
          zones['Left Edge'] += 1;
        } else if (cx > 0.8) {
          zones['Right Edge'] += 1;
        } else {
          zones['Interior Quadrant'] += 1;
        }
      });
    });
    return Object.entries(zones).map(([zone, count]) => ({ zone, count }));
  }, [filteredRecords]);

  const handleExportCsv = () => {
    exportToCsv(
      `waferai-real-analytics-${dateFilter}.csv`,
      [
        'Inspection ID',
        'Wafer ID',
        'Mode',
        'Unified Verdict',
        'Predicted Class',
        'Cls Confidence',
        'Anomaly Score',
        'Anomaly Status',
        'Suspicious Regions',
        'Latency (s)',
        'Timestamp',
      ],
      filteredRecords.map((r) => [
        r.id,
        r.waferId,
        r.inspectionMode ?? 'classification',
        r.unifiedStatus ?? r.status,
        r.predictedClass,
        formatConfidencePercent(r.confidence, r.confidenceAvailable),
        r.anomalyScore.toFixed(3),
        r.anomalyStatus ?? 'N/A',
        r.defectRegionsCount,
        r.processingTime.toFixed(3),
        r.timestamp,
      ])
    );
    pushToast({
      title: 'Analytics CSV exported',
      description: `Exported ${filteredRecords.length} inspection record(s).`,
      variant: 'success',
    });
  };

  return (
    <div className="space-y-5">
      <PageHeader
        title="Inspection & Anomaly Analytics"
        description={`Real statistics computed exclusively from persisted SQLite inspections (${filteredRecords.length} records matched).`}
        badge={<Badge variant="secondary">Live SQLite Aggregation</Badge>}
        actions={
          <>
              <select
                value={dateFilter}
                onChange={(e) => setDateFilter(e.target.value as DateFilter)}
                className="h-9 rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs font-medium text-[#202B3C] focus:border-[#5279C7] focus:outline-none"
                aria-label="Date range filter"
              >
                <option value="all">All Time</option>
                <option value="24h">Last 24 Hours</option>
                <option value="7d">Last 7 Days</option>
                <option value="30d">Last 30 Days</option>
              </select>

              <div className="flex items-center gap-1.5 rounded-lg border border-[#D5DCE4] bg-white px-2.5">
                <Filter className="h-3.5 w-3.5 text-[#5A6779]" />
                <select
                  value={categoryFilter}
                  onChange={(e) => setCategoryFilter(e.target.value as 'All' | DefectCategory)}
                  className="h-9 bg-transparent text-xs font-medium text-[#202B3C] focus:outline-none"
                  aria-label="Category filter"
                >
                <option value="All">All Categories</option>
                {DEFECT_CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
                <option value="Unclassified">Unclassified (Unknown Anomaly)</option>
              </select>
            </div>

            <Button
              variant="outline"
              size="sm"
              onClick={handleExportCsv}
              disabled={filteredRecords.length === 0}
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </Button>
          </>
        }
      />

      <DemoBanner />

      {filteredRecords.length === 0 ? (
        <EmptyState
          icon={<BarChart3 className="h-6 w-6" />}
          title="No Inspection Records Available for Analytics"
          description="All analytics are calculated strictly from real SQLite inspections. Run wafer inspections in the Wafer Inspection or Anomaly Detection workspace to populate live charts."
        />
      ) : (
        <>
          {/* Row 1: Classification vs Anomaly Verdict + Known Defect Distribution */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <Card className="lg:col-span-5">
              <CardHeader
                title="Normal vs Anomalous & Classification Comparison"
                subtitle="Unified verdicts across inspected wafers"
              />
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={normalVsAnomalous.filter((x) => x.count > 0)}
                        dataKey="count"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={54}
                        outerRadius={86}
                        paddingAngle={2}
                      >
                        {normalVsAnomalous
                          .filter((x) => x.count > 0)
                          .map((entry) => (
                            <Cell key={entry.name} fill={entry.color} />
                          ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          borderRadius: '10px',
                          border: '1px solid #D5DCE4',
                          backgroundColor: '#F7F8FA',
                          fontSize: '12px',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card className="lg:col-span-7">
              <CardHeader
                title="Known Defect Class Distribution"
                subtitle="Observed predictions by wafer-map category"
              />
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={knownDefectDist} margin={{ top: 8, right: 12, left: -12, bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#D5DCE4" vertical={false} />
                      <XAxis dataKey="category" tick={{ fontSize: 11, fill: '#5A6779' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#5A6779' }} />
                      <Tooltip
                        contentStyle={{
                          borderRadius: '10px',
                          border: '1px solid #D5DCE4',
                          backgroundColor: '#F7F8FA',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="count" name="Wafers" radius={[4, 4, 0, 0]}>
                        {knownDefectDist.map((entry) => (
                          <Cell key={entry.category} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Row 2: Throughput & Unknown Anomaly Trend + Anomaly Score Histogram */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <Card className="lg:col-span-7">
              <CardHeader
                title="Inspection Throughput & Unknown Anomaly Trend"
                subtitle="Daily volume split by Normal, Known Defect, and Unknown Anomaly"
              />
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={dailyTrend} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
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
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Line type="monotone" dataKey="total" name="Throughput" stroke="#5279C7" strokeWidth={2.2} />
                      <Line type="monotone" dataKey="knownDefect" name="Known Defect" stroke="#D46F78" strokeWidth={2.2} />
                      <Line type="monotone" dataKey="unknownAnomaly" name="Unknown Anomaly" stroke="#D6A45D" strokeWidth={2.2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card className="lg:col-span-5">
              <CardHeader
                title="PatchCore Anomaly Score Distribution"
                subtitle="Raw distance score buckets relative to 75.83 threshold"
              />
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={anomalyScoreHist} margin={{ top: 8, right: 10, left: -14, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#D5DCE4" vertical={false} />
                      <XAxis dataKey="bucket" tick={{ fontSize: 10, fill: '#5A6779' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#5A6779' }} />
                      <Tooltip
                        contentStyle={{
                          borderRadius: '10px',
                          border: '1px solid #D5DCE4',
                          backgroundColor: '#F7F8FA',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="count" name="Wafers" fill="#5279C7" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Model-Wise Volume */}
          <Card>
            <CardHeader
              title="Model-Wise Inspection Volume"
              subtitle="Distribution of executed inspection pipelines across persisted records"
            />
            <CardContent>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                {modelWiseStats.map((m) => (
                  <div
                    key={m.model}
                    className="rounded-lg border border-[#D5DCE4] bg-white p-3.5 text-xs"
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: m.color }}
                      />
                      <span className="font-medium text-[#5A6779]">{m.model}</span>
                    </div>
                    <p className="mt-1.5 font-mono text-xl font-bold text-[#202B3C] tabular-nums">{m.count}</p>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* Row 3: Severity Distribution + Most Frequently Flagged Spatial Zones */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <Card>
              <CardHeader
                title="Anomaly & Defect Severity Distribution"
                subtitle="Risk tier distribution across matched records"
              />
              <CardContent>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={anomalySeverityDist} margin={{ top: 8, right: 10, left: -14, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#D5DCE4" vertical={false} />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#5A6779' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#5A6779' }} />
                      <Tooltip
                        contentStyle={{
                          borderRadius: '10px',
                          border: '1px solid #D5DCE4',
                          backgroundColor: '#F7F8FA',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="count" name="Wafers" radius={[4, 4, 0, 0]}>
                        {anomalySeverityDist.map((s) => (
                          <Cell key={s.name} fill={s.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader
                title="Most Frequently Flagged Spatial Zones"
                subtitle="Aggregated from localized suspicious region centroids"
              />
              <CardContent>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={flaggedZoneFrequency} margin={{ top: 8, right: 10, left: -14, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#D5DCE4" vertical={false} />
                      <XAxis dataKey="zone" tick={{ fontSize: 10, fill: '#5A6779' }} />
                      <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#5A6779' }} />
                      <Tooltip
                        contentStyle={{
                          borderRadius: '10px',
                          border: '1px solid #D5DCE4',
                          backgroundColor: '#F7F8FA',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="count" name="Flagged Regions" fill="#D6A45D" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}
