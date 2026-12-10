import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Download,
  Printer,
  Calendar,
  CheckCircle2,
  AlertTriangle,
  FileSpreadsheet,
} from 'lucide-react';
import { isNominalWaferClass } from '@/data/waferCatalog';
import { useWaferStore } from '@/store/useWaferStore';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge, SeverityBadge } from '@/components/ui/Badge';
import { EmptyState } from '@/components/ui/EmptyState';
import { DemoBanner } from '@/components/ui/DemoBanner';
import { exportToCsv, formatConfidencePercent, formatDateTime } from '@/utils/formatters';
import { DefectSeverity } from '@/types/wafer';

type ReportRange = 'all' | '24h' | '7d' | '30d';

const RANGE_LABELS: Record<ReportRange, string> = {
  all: 'All Persisted Inspections',
  '24h': 'Last 24 Hours',
  '7d': 'Last 7 Days',
  '30d': 'Last 30 Days',
};

export function QualityReportsPage() {
  const navigate = useNavigate();
  const settings = useWaferStore((s) => s.settings);
  const history = useWaferStore((s) => s.history);
  const pushToast = useWaferStore((s) => s.pushToast);
  const [range, setRange] = useState<ReportRange>('all');
  const [selectedRecordId, setSelectedRecordId] = useState<string>('');

  const records = useMemo(() => {
    const now = Date.now();
    const cutoffMs =
      range === '24h'
        ? 24 * 3600 * 1000
        : range === '7d'
        ? 7 * 24 * 3600 * 1000
        : range === '30d'
        ? 30 * 24 * 3600 * 1000
        : Infinity;
    return history.filter((r) => {
      if (cutoffMs === Infinity) return true;
      const ts = new Date(r.timestamp).getTime();
      return Number.isFinite(ts) ? now - ts <= cutoffMs : true;
    });
  }, [history, range]);

  const summary = useMemo(() => {
    const total = records.length;
    const passed = records.filter((r) => r.status === 'Passed').length;
    const defective = records.filter(
      (r) =>
        (!isNominalWaferClass(r.predictedClass) &&
          r.predictedClass !== 'Uncalibrated' &&
          !(r.predictedClass === 'Unclassified' && r.anomalyDetected == null)) ||
        r.anomalyDetected === true
    ).length;
    const reviewReq = records.filter((r) => r.status === 'Review Required').length;
    return {
      label: RANGE_LABELS[range],
      total,
      passed,
      defective,
      reviewReq,
      passRate: total > 0 ? ((passed / total) * 100).toFixed(1) : '0.0',
    };
  }, [records, range]);

  const distributionRows = useMemo(() => {
    const grouped = new Map<
      string,
      {
        label: string;
        count: number;
        severity: DefectSeverity;
        confValues: number[];
      }
    >();
    records.forEach((r) => {
      const label = r.predictedClass;
      const existing = grouped.get(label) ?? {
        label,
        count: 0,
        severity: r.severity,
        confValues: [],
      };
      existing.count += 1;
      if (r.confidenceAvailable !== false && r.confidence != null && Number.isFinite(r.confidence)) {
        existing.confValues.push(r.confidence);
      }
      grouped.set(label, existing);
    });

    return Array.from(grouped.values())
      .sort((a, b) => b.count - a.count)
      .map((g) => {
        const avgConf =
          g.confValues.length > 0
            ? g.confValues.reduce((a, b) => a + b, 0) / g.confValues.length
            : null;
        return {
          category: g.label,
          count: g.count,
          share: summary.total > 0 ? ((g.count / summary.total) * 100).toFixed(1) : '0.0',
          severity: g.severity,
          avgConfidence: formatConfidencePercent(avgConf, avgConf != null),
        };
      });
  }, [records, summary.total]);

  const modelBreakdown = useMemo(() => {
    const specs = [
      { id: 'complete', name: 'Complete AI (Multi-Model)' },
      { id: 'classification', name: 'ResNet18 Classifier' },
      { id: 'anomaly', name: 'PatchCore Anomaly Detection' },
    ];
    return specs.map((s) => {
      const subset = records.filter((r) => (r.inspectionMode ?? 'classification') === s.id);
      const meanLat =
        subset.length > 0
          ? `${(subset.reduce((a, b) => a + b.processingTime, 0) / subset.length).toFixed(3)}s`
          : '—';
      return { name: s.name, count: subset.length, meanLat };
    });
  }, [records]);

  const severityRows = useMemo(() => {
    const tiers: Array<{ tier: DefectSeverity; action: string }> = [
      { tier: 'Critical', action: 'Immediate lot quarantine & chamber check' },
      { tier: 'High', action: 'Engineering review before downstream step' },
      { tier: 'Medium', action: 'Monitor SPC trend across next 3 lots' },
      { tier: 'Low', action: 'Baseline pass / standard release' },
    ];
    return tiers.map((t) => ({
      ...t,
      count: records.filter((r) => r.severity === t.tier).length,
    }));
  }, [records]);

  const selectedRecord = useMemo(() => {
    if (records.length === 0) return null;
    return records.find((r) => r.id === selectedRecordId) ?? records[0];
  }, [records, selectedRecordId]);

  const handleDownloadCsv = () => {
    exportToCsv(
      `waferai-quality-report-${range}.csv`,
      [
        'Inspection ID',
        'Wafer ID',
        'Filename',
        'Model Mode',
        'Result / Class',
        'Confidence',
        'PatchCore Score',
        'Severity',
        'Status',
        'Timestamp',
      ],
      records.map((r) => [
        r.id,
        r.waferId,
        r.fileName,
        r.inspectionMode ?? 'classification',
        r.predictedClass,
        formatConfidencePercent(r.confidence, r.confidenceAvailable),
        r.anomalyStatus ? r.anomalyScore.toFixed(4) : 'N/A',
        r.severity,
        r.status,
        r.timestamp,
      ])
    );
    pushToast({
      title: 'Quality Report CSV downloaded',
      description: `Exported ${records.length} inspection record(s).`,
      variant: 'success',
    });
  };

  return (
    <div className="space-y-6">
      <div className="no-print">
        <PageHeader
          title="Quality Reports"
          description="Audit-ready semiconductor inspection summary, defect breakdown, and printable reports from real SQLite records."
          badge={<Badge variant="secondary">{summary.total} Records</Badge>}
          actions={
            <>
              <div className="flex items-center gap-1.5 rounded-lg border border-[#D5DCE4] bg-white px-3">
                <Calendar className="h-3.5 w-3.5 text-[#5A6779]" />
                <select
                  value={range}
                  onChange={(e) => setRange(e.target.value as ReportRange)}
                  className="h-9 bg-transparent text-xs font-medium text-[#202B3C] focus:outline-none"
                  aria-label="Report date range"
                >
                  <option value="all">All Time</option>
                  <option value="24h">Last 24 Hours</option>
                  <option value="7d">Last 7 Days</option>
                  <option value="30d">Last 30 Days</option>
                </select>
              </div>

              <Button
                variant="outline"
                size="sm"
                onClick={handleDownloadCsv}
                disabled={records.length === 0}
              >
                <Download className="h-3.5 w-3.5" />
                Export CSV
              </Button>
              <Button
                variant="primary"
                size="sm"
                onClick={() => window.print()}
                disabled={records.length === 0}
              >
                <Printer className="h-3.5 w-3.5" />
                Print Report
              </Button>
            </>
          }
        />
      </div>

      <DemoBanner context="Connect FastAPI backend to generate reports from persisted SQLite records" />

      {records.length === 0 ? (
        <EmptyState
          icon={<FileSpreadsheet className="h-6 w-6" />}
          title="No Inspections Match Reporting Window"
          description="Quality reports aggregate real SQLite records only. Run wafer inspections or widen the date filter above."
          action={
            <Button variant="primary" size="sm" onClick={() => navigate('/inspection')}>
              Open Wafer Inspection
            </Button>
          }
        />
      ) : (
        <Card className="p-6 sm:p-8">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#D5DCE4] pb-5">
            <div>
              <p className="font-mono text-xs font-semibold uppercase tracking-wider text-[#5279C7]">
                WaferAI Metrology Quality Audit
              </p>
              <h2 className="mt-1 text-lg font-bold text-[#202B3C]">
                Wafer Inspection &amp; Yield Quality Report
              </h2>
              <p className="mt-0.5 text-xs text-[#5A6779]">
                Facility: {settings.fabFacility} · Prepared by: {settings.userName}
              </p>
            </div>
            <div className="text-right text-xs">
              <p className="font-semibold text-[#202B3C]">Reporting Window</p>
              <p className="mt-0.5 text-[#5A6779]">{summary.label}</p>
              <p className="mt-1 font-mono text-[11px] text-[#5A6779]">
                Generated: {new Date().toLocaleDateString('en-US')}
              </p>
            </div>
          </div>

          <div className="print-break-inside-avoid mt-6 grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-[#D5DCE4] bg-white p-4">
              <p className="text-[11px] font-medium text-[#5A6779]">Total Inspections</p>
              <p className="mt-1.5 font-mono text-2xl font-bold text-[#202B3C]">
                {summary.total.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl border border-[#D5DCE4] bg-white p-4">
              <p className="text-[11px] font-medium text-[#5A6779]">Passed / Nominal</p>
              <p className="mt-1.5 font-mono text-2xl font-bold text-[#3E857B]">
                {summary.passed.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl border border-[#D5DCE4] bg-white p-4">
              <p className="text-[11px] font-medium text-[#5A6779]">Defective / Anomalous</p>
              <p className="mt-1.5 font-mono text-2xl font-bold text-[#B24C56]">
                {summary.defective.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl border border-[#D5DCE4] bg-white p-4">
              <p className="text-[11px] font-medium text-[#5A6779]">Pass Rate</p>
              <p className="mt-1.5 font-mono text-2xl font-bold text-[#5279C7]">
                {summary.passRate}%
              </p>
            </div>
          </div>

          {/* Model Execution Summary */}
          <div className="print-break-inside-avoid mt-7">
            <h3 className="text-sm font-semibold text-[#202B3C]">Model Execution Summary</h3>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
              {modelBreakdown.map((m) => (
                <div
                  key={m.name}
                  className="rounded-lg border border-[#D5DCE4] bg-white p-3 text-xs"
                >
                  <p className="truncate font-medium text-[#5A6779]">{m.name}</p>
                  <div className="mt-1.5 flex items-baseline justify-between">
                    <span className="font-mono text-lg font-bold text-[#202B3C]">{m.count}</span>
                    <span className="font-mono text-[11px] text-[#5A6779]">{m.meanLat}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Observed Results Table */}
          <div className="print-break-inside-avoid mt-7">
            <h3 className="text-sm font-semibold text-[#202B3C]">
              Observed Outcome &amp; Defect Summary
            </h3>
            <div className="mt-3 overflow-x-auto rounded-lg border border-[#D5DCE4] bg-white">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#D5DCE4] bg-[#E9EDF2]/65 text-[11px] font-semibold uppercase tracking-wider text-[#5A6779]">
                  <tr>
                    <th className="px-4 py-2.5">Category / Detection</th>
                    <th className="px-4 py-2.5">Count</th>
                    <th className="px-4 py-2.5">Share</th>
                    <th className="px-4 py-2.5">Severity</th>
                    <th className="px-4 py-2.5">Avg Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#D5DCE4]">
                  {distributionRows.map((row) => (
                    <tr key={row.category} className="hover:bg-[#E9EDF2]/35">
                      <td className="px-4 py-2.5 font-semibold text-[#202B3C]">{row.category}</td>
                      <td className="px-4 py-2.5 font-mono">{row.count.toLocaleString()}</td>
                      <td className="px-4 py-2.5 font-mono">{row.share}%</td>
                      <td className="px-4 py-2.5">
                        <SeverityBadge severity={row.severity} />
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[#5279C7]">{row.avgConfidence}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Severity Triage */}
          <div className="print-break-inside-avoid mt-7">
            <h3 className="text-sm font-semibold text-[#202B3C]">Severity Triage &amp; Actions</h3>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {severityRows.map((s) => (
                <div
                  key={s.tier}
                  className="flex items-start gap-3 rounded-lg border border-[#D5DCE4] bg-white p-3.5 text-xs"
                >
                  {s.tier === 'Critical' || s.tier === 'High' ? (
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#D46F78]" />
                  ) : (
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#54A69A]" />
                  )}
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-[#202B3C]">{s.tier}</span>
                      <span className="font-mono text-[#5A6779]">
                        ({s.count.toLocaleString()} records)
                      </span>
                    </div>
                    <p className="mt-1 text-[#5A6779]">{s.action}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Individual Wafer Inspection Visualization Preview */}
          {selectedRecord && (
            <div className="print-break-inside-avoid mt-7 border-t border-[#D5DCE4] pt-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-[#202B3C]">
                    Inspection Visualization &amp; Record Detail
                  </h3>
                  <p className="mt-0.5 text-xs text-[#5A6779]">
                    Timestamp: {formatDateTime(selectedRecord.timestamp)} ·{' '}
                    {selectedRecord.modelArchitecture ?? 'ResNet18'}
                    {selectedRecord.anomalyArchitecture
                      ? ` / ${selectedRecord.anomalyArchitecture}`
                      : ''}
                  </p>
                </div>
                <select
                  value={selectedRecord.id}
                  onChange={(e) => setSelectedRecordId(e.target.value)}
                  className="no-print h-9 max-w-xs rounded-lg border border-[#D5DCE4] bg-white px-3 font-mono text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none"
                  aria-label="Select inspection record for report preview"
                >
                  {records.slice(0, 25).map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.waferId} · {r.predictedClass} ({r.inspectionMode ?? 'classification'})
                    </option>
                  ))}
                </select>
              </div>

              <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-12">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:col-span-7">
                  <div className="overflow-hidden rounded-lg border border-[#D5DCE4] bg-white">
                    <div className="border-b border-[#D5DCE4] bg-[#E9EDF2]/60 px-3 py-1.5 font-mono text-[10px] font-semibold uppercase text-[#5A6779]">
                      Original Capture
                    </div>
                    <div className="flex aspect-square items-center justify-center bg-[#202B3C] p-2">
                      <img
                        src={selectedRecord.imageDataUrl}
                        alt={`${selectedRecord.waferId} original`}
                        className="max-h-full max-w-full rounded object-contain"
                      />
                    </div>
                  </div>

                  <div className="overflow-hidden rounded-lg border border-[#D5DCE4] bg-white">
                    <div className="border-b border-[#D5DCE4] bg-[#E9EDF2]/60 px-3 py-1.5 font-mono text-[10px] font-semibold uppercase text-[#5A6779]">
                      ResNet18 Grad-CAM
                    </div>
                    <div className="flex aspect-square items-center justify-center bg-[#202B3C] p-2">
                      {selectedRecord.gradcamOverlayUrl || selectedRecord.heatmapUrl ? (
                        <img
                          src={selectedRecord.gradcamOverlayUrl || selectedRecord.heatmapUrl}
                          alt={`${selectedRecord.waferId} Grad-CAM`}
                          className="max-h-full max-w-full rounded object-contain"
                        />
                      ) : (
                        <span className="px-3 text-center text-[11px] text-[#96A4B8]">
                          Not run in PatchCore-only mode
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="overflow-hidden rounded-lg border border-[#D5DCE4] bg-white">
                    <div className="border-b border-[#D5DCE4] bg-[#E9EDF2]/60 px-3 py-1.5 font-mono text-[10px] font-semibold uppercase text-[#5A6779]">
                      PatchCore Anomaly
                    </div>
                    <div className="flex aspect-square items-center justify-center bg-[#202B3C] p-2">
                      {selectedRecord.anomalyOverlayUrl || selectedRecord.anomalyHeatmapUrl ? (
                        <img
                          src={selectedRecord.anomalyOverlayUrl || selectedRecord.anomalyHeatmapUrl}
                          alt={`${selectedRecord.waferId} anomaly`}
                          className="max-h-full max-w-full rounded object-contain"
                        />
                      ) : (
                        <span className="px-3 text-center text-[11px] text-[#96A4B8]">
                          Not run in ResNet18-only mode
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                <div className="space-y-2.5 text-xs lg:col-span-5">
                  <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-[#5A6779]">
                      Defect Classification (ResNet18)
                    </p>
                    <div className="mt-1.5 flex items-center justify-between">
                      <span className="font-semibold text-[#202B3C]">
                        {selectedRecord.inspectionMode === 'anomaly'
                          ? 'Not Executed'
                          : selectedRecord.predictedClass}
                      </span>
                      <span className="font-mono font-semibold text-[#5279C7]">
                        {formatConfidencePercent(
                          selectedRecord.confidence,
                          selectedRecord.confidenceAvailable
                        )}
                      </span>
                    </div>
                  </div>

                  <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-[#5A6779]">
                      Anomaly Analysis (PatchCore)
                    </p>
                    <div className="mt-1.5 flex items-center justify-between">
                      <span className="font-semibold text-[#202B3C]">
                        {selectedRecord.anomalyStatus ?? 'Not Executed'}
                      </span>
                      <span className="font-mono font-semibold text-[#9A6F32]">
                        {selectedRecord.anomalyStatus
                          ? `Score ${selectedRecord.anomalyScore.toFixed(4)}`
                          : 'N/A'}
                      </span>
                    </div>
                    {selectedRecord.anomalyThreshold != null && (
                      <p className="mt-1 font-mono text-[11px] text-[#5A6779]">
                        Threshold: {selectedRecord.anomalyThreshold.toFixed(4)} · Regions:{' '}
                        {selectedRecord.defectRegionsCount}
                      </p>
                    )}
                  </div>

                  <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                    <div className="flex items-center justify-between">
                      <span className="text-[#5A6779]">Wafer / Lot</span>
                      <span className="font-mono font-semibold text-[#202B3C]">
                        {selectedRecord.waferId} · {selectedRecord.lotId}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between">
                      <span className="text-[#5A6779]">Resolution / Latency</span>
                      <span className="font-mono text-[#5A6779]">
                        {selectedRecord.imageWidth}×{selectedRecord.imageHeight} ·{' '}
                        {selectedRecord.processingTime.toFixed(3)}s
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
