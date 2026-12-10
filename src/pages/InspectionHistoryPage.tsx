import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ArrowUpDown,
  Download,
  ExternalLink,
  Eye,
  RefreshCw,
  Search,
  Trash2,
  X,
  History as HistoryIcon,
} from 'lucide-react';
import { useWaferStore } from '@/store/useWaferStore';
import { DEFECT_CATEGORIES } from '@/data/waferCatalog';
import { DefectCategory, DefectSeverity, InspectionRecord, InspectionStatus } from '@/types/wafer';
import { Card } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge, SeverityBadge, StatusBadge } from '@/components/ui/Badge';
import { ConfirmDialog } from '@/components/ui/ConfirmDialog';
import { DemoBanner } from '@/components/ui/DemoBanner';
import { PageHeader } from '@/components/ui/PageHeader';
import { EmptyState } from '@/components/ui/EmptyState';
import { exportToCsv, formatBytes, formatConfidencePercent, formatDateTime } from '@/utils/formatters';
import { cn } from '@/utils/cn';

type SortField = 'timestamp' | 'confidence' | 'processingTime' | 'waferId';

export function InspectionHistoryPage() {
  const navigate = useNavigate();
  const history = useWaferStore((s) => s.history);
  const historyLoading = useWaferStore((s) => s.historyLoading);
  const syncHistoryFromBackend = useWaferStore((s) => s.syncHistoryFromBackend);
  const deleteInspection = useWaferStore((s) => s.deleteInspection);
  const setReopenedInspection = useWaferStore((s) => s.setReopenedInspection);
  const pushToast = useWaferStore((s) => s.pushToast);

  const [query, setQuery] = useState('');
  const [modelFilter, setModelFilter] = useState<'All' | 'complete' | 'classification' | 'anomaly'>('All');
  const [dateFilter, setDateFilter] = useState<'all' | '24h' | '7d' | '30d'>('all');
  const [classFilter, setClassFilter] = useState<'All' | DefectCategory>('All');
  const [severityFilter, setSeverityFilter] = useState<'All' | DefectSeverity>('All');
  const [statusFilter, setStatusFilter] = useState<'All' | InspectionStatus>('All');

  const [sortField, setSortField] = useState<SortField>('timestamp');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [page, setPage] = useState(1);
  const pageSize = 8;

  const [modalRecord, setModalRecord] = useState<InspectionRecord | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<InspectionRecord | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const now = Date.now();
    const cutoffMs =
      dateFilter === '24h'
        ? 24 * 3600 * 1000
        : dateFilter === '7d'
        ? 7 * 24 * 3600 * 1000
        : dateFilter === '30d'
        ? 30 * 24 * 3600 * 1000
        : Infinity;

    return history
      .filter((item) => {
        if (modelFilter !== 'All' && (item.inspectionMode ?? 'classification') !== modelFilter) {
          return false;
        }
        if (cutoffMs !== Infinity) {
          const ts = new Date(item.timestamp).getTime();
          if (Number.isFinite(ts) && now - ts > cutoffMs) return false;
        }
        if (classFilter !== 'All' && item.predictedClass !== classFilter) return false;
        if (severityFilter !== 'All' && item.severity !== severityFilter) return false;
        if (statusFilter !== 'All' && item.status !== statusFilter) return false;
        if (q) {
          return (
            item.waferId.toLowerCase().includes(q) ||
            item.lotId.toLowerCase().includes(q) ||
            item.predictedClass.toLowerCase().includes(q) ||
            item.fileName.toLowerCase().includes(q)
          );
        }
        return true;
      })
      .sort((a, b) => {
        let cmp = 0;
        if (sortField === 'timestamp') {
          cmp = new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime();
        } else if (sortField === 'confidence') {
          cmp = (a.confidence ?? -1) - (b.confidence ?? -1);
        } else if (sortField === 'processingTime') {
          cmp = a.processingTime - b.processingTime;
        } else {
          cmp = a.waferId.localeCompare(b.waferId);
        }
        return sortDir === 'asc' ? cmp : -cmp;
      });
  }, [history, query, modelFilter, dateFilter, classFilter, severityFilter, statusFilter, sortField, sortDir]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pageItems = filtered.slice((safePage - 1) * pageSize, safePage * pageSize);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortField(field);
      setSortDir('desc');
    }
  };

  const handleExportCsv = () => {
    exportToCsv(
      'waferai-inspection-history.csv',
      [
        'Inspection ID',
        'Wafer ID',
        'Lot ID',
        'Fab Line',
        'Process Step',
        'Inspection Mode',
        'Predicted Class',
        'Confidence',
        'Severity',
        'Inference Time (s)',
        'Status',
        'Model Version',
        'Timestamp',
      ],
      filtered.map((r) => [
        r.id,
        r.waferId,
        r.lotId,
        r.fabLine,
        r.processStep,
        r.inspectionMode ?? 'classification',
        r.predictedClass,
        formatConfidencePercent(r.confidence, r.confidenceAvailable),
        r.severity,
        r.processingTime.toFixed(3),
        r.status,
        r.modelVersion ?? 'N/A',
        r.timestamp,
      ])
    );
    pushToast({
      title: 'History CSV exported',
      description: `Exported ${filtered.length} inspection record(s).`,
      variant: 'success',
    });
  };

  const handleReopen = (record: InspectionRecord) => {
    setReopenedInspection(record);
    navigate('/inspection');
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      await deleteInspection(deleteTarget.id);
      pushToast({
        title: 'Inspection record deleted',
        description: `${deleteTarget.waferId} removed from SQLite database.`,
        variant: 'info',
      });
      if (modalRecord?.id === deleteTarget.id) setModalRecord(null);
    } catch (err) {
      pushToast({
        title: 'Delete failed',
        description: err instanceof Error ? err.message : 'Could not delete record.',
        variant: 'error',
      });
    } finally {
      setDeleteTarget(null);
    }
  };

  return (
    <div className="space-y-5">
      <PageHeader
        title="Inspection History"
        description="Persisted SQLite wafer inspection ledger synced with FastAPI /api/v1/history."
        badge={<Badge variant="outline">{history.length} SQLite Records</Badge>}
        actions={
          <>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void syncHistoryFromBackend()}
              disabled={historyLoading}
            >
              <RefreshCw className={cn('h-3.5 w-3.5', historyLoading && 'animate-spin')} />
              Sync
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={handleExportCsv}
              disabled={filtered.length === 0}
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV ({filtered.length})
            </Button>
          </>
        }
      />

      <DemoBanner context="Connect FastAPI backend to load persisted SQLite inspection records" />

      <Card className="p-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-7">
          <div className="relative sm:col-span-2">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#5A6779]" />
            <input
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Search Wafer ID, Lot ID, filename, or class..."
              className="h-9 w-full rounded-lg border border-[#D5DCE4] bg-white pl-8 pr-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
            />
          </div>

          <select
            value={modelFilter}
            onChange={(e) => {
              setModelFilter(
                e.target.value as 'All' | 'complete' | 'classification' | 'anomaly'
              );
              setPage(1);
            }}
            className="h-9 rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none"
            aria-label="Model filter"
          >
            <option value="All">All Models</option>
            <option value="complete">Combined AI</option>
            <option value="classification">ResNet18</option>
            <option value="anomaly">PatchCore</option>
          </select>

          <select
            value={dateFilter}
            onChange={(e) => {
              setDateFilter(e.target.value as 'all' | '24h' | '7d' | '30d');
              setPage(1);
            }}
            className="h-9 rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none"
            aria-label="Date filter"
          >
            <option value="all">All Dates</option>
            <option value="24h">Last 24 Hours</option>
            <option value="7d">Last 7 Days</option>
            <option value="30d">Last 30 Days</option>
          </select>

          <select
            value={classFilter}
            onChange={(e) => {
              setClassFilter(e.target.value as 'All' | DefectCategory);
              setPage(1);
            }}
            className="h-9 rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none"
          >
            <option value="All">All Defect Classes</option>
            {DEFECT_CATEGORIES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>

          <select
            value={severityFilter}
            onChange={(e) => {
              setSeverityFilter(e.target.value as 'All' | DefectSeverity);
              setPage(1);
            }}
            className="h-9 rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none"
          >
            <option value="All">All Severities</option>
            <option value="Low">Low</option>
            <option value="Medium">Medium</option>
            <option value="High">High</option>
            <option value="Critical">Critical</option>
          </select>

          <select
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value as 'All' | InspectionStatus);
              setPage(1);
            }}
            className="h-9 rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none"
          >
            <option value="All">All Statuses</option>
            <option value="Passed">Passed</option>
            <option value="Review Required">Review Required</option>
            <option value="Failed">Failed</option>
          </select>
        </div>

        {(query ||
          modelFilter !== 'All' ||
          dateFilter !== 'all' ||
          classFilter !== 'All' ||
          severityFilter !== 'All' ||
          statusFilter !== 'All') && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#D5DCE4] pt-3 text-xs">
            <span className="text-[#5A6779]">
              Showing <strong className="font-mono text-[#202B3C]">{filtered.length}</strong> of{' '}
              <span className="font-mono">{history.length}</span> persisted inspections
            </span>
            <button
              type="button"
              onClick={() => {
                setQuery('');
                setModelFilter('All');
                setDateFilter('all');
                setClassFilter('All');
                setSeverityFilter('All');
                setStatusFilter('All');
                setPage(1);
              }}
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium text-[#5279C7] hover:bg-[#EEF3FA]"
            >
              <X className="h-3.5 w-3.5" />
              Reset Filters
            </button>
          </div>
        )}
      </Card>

      <Card>
        <div className="overflow-x-auto bg-white">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#D5DCE4] bg-[#E9EDF2]/65 text-[11px] font-semibold uppercase tracking-wider text-[#5A6779]">
              <tr>
                <th className="px-4 py-3">
                  <button
                    onClick={() => handleSort('waferId')}
                    className="inline-flex items-center gap-1 hover:text-[#202B3C]"
                  >
                    Wafer / Lot <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-4 py-3">Classification / Engine</th>
                <th className="px-4 py-3">
                  <button
                    onClick={() => handleSort('confidence')}
                    className="inline-flex items-center gap-1 hover:text-[#202B3C]"
                  >
                    Confidence <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-4 py-3">Severity</th>
                <th className="px-4 py-3">
                  <button
                    onClick={() => handleSort('timestamp')}
                    className="inline-flex items-center gap-1 hover:text-[#202B3C]"
                  >
                    Inspection Date <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-4 py-3">
                  <button
                    onClick={() => handleSort('processingTime')}
                    className="inline-flex items-center gap-1 hover:text-[#202B3C]"
                  >
                    Latency <ArrowUpDown className="h-3 w-3" />
                  </button>
                </th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#D5DCE4]">
              {pageItems.map((row) => (
                <tr key={row.id} className="transition-colors hover:bg-[#E9EDF2]/35">
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-3">
                      <img
                        src={row.thumbnailDataUrl}
                        alt={row.waferId}
                        className="h-9 w-9 shrink-0 rounded-lg border border-[#D5DCE4] bg-[#202B3C] object-cover"
                      />
                      <div>
                        <p className="font-mono font-semibold text-[#202B3C]">{row.waferId}</p>
                        <p className="text-[11px] text-[#5A6779]">
                          {row.lotId} · {row.processStep}
                        </p>
                      </div>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-semibold text-[#202B3C]">{row.predictedClass}</span>
                      <Badge variant="outline">
                        {row.inspectionMode === 'anomaly'
                          ? 'PatchCore'
                          : row.inspectionMode === 'complete'
                          ? 'Combined AI'
                          : 'ResNet18'}
                      </Badge>
                    </div>
                  </td>
                  <td
                    className={cn(
                      'px-4 py-3 font-mono font-semibold',
                      row.confidenceAvailable !== false && row.confidence != null
                        ? 'text-[#5279C7]'
                        : 'text-[#5A6779]'
                    )}
                  >
                    {formatConfidencePercent(row.confidence, row.confidenceAvailable)}
                  </td>
                  <td className="px-4 py-3">
                    <SeverityBadge severity={row.severity} />
                  </td>
                  <td className="px-4 py-3 text-[#5A6779]">{formatDateTime(row.timestamp)}</td>
                  <td className="px-4 py-3 font-mono text-[#5A6779]">
                    {row.processingTime.toFixed(3)}s
                  </td>
                  <td className="px-4 py-3">
                    <StatusBadge status={row.status} />
                  </td>
                  <td className="px-4 py-3 text-right">
                    <div className="inline-flex items-center gap-1">
                      <button
                        onClick={() => setModalRecord(row)}
                        className="rounded p-1.5 text-[#5A6779] hover:bg-[#E9EDF2] hover:text-[#202B3C]"
                        title="View details"
                      >
                        <Eye className="h-4 w-4" />
                      </button>
                      <button
                        onClick={() => handleReopen(row)}
                        className="rounded p-1.5 text-[#5279C7] hover:bg-[#EEF3FA]"
                        title="Reopen in Wafer Inspection Workspace"
                      >
                        <ExternalLink className="h-4 w-4" />
                      </button>
                      <button
                        onClick={() => setDeleteTarget(row)}
                        className="rounded p-1.5 text-[#5A6779] hover:bg-[#FBEFF0] hover:text-[#D46F78]"
                        title="Delete record"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {pageItems.length === 0 && (
          <div className="p-6">
            <EmptyState
              icon={<HistoryIcon className="h-6 w-6" />}
              title={history.length === 0 ? 'No Inspections Persisted Yet' : 'No Matching Inspections'}
              description={
                history.length === 0
                  ? 'Run an inspection in the Wafer Inspection Workspace to store predictions in SQLite.'
                  : 'Adjust your search filters to view other persisted records.'
              }
            />
          </div>
        )}

        <div className="flex items-center justify-between border-t border-[#D5DCE4] bg-[#F7F8FA] px-4 py-3 text-xs text-[#5A6779]">
          <span>
            Showing {filtered.length === 0 ? 0 : (safePage - 1) * pageSize + 1}–
            {Math.min(safePage * pageSize, filtered.length)} of {filtered.length} records
          </span>
          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              Previous
            </Button>
            <span className="font-mono text-xs text-[#202B3C]">
              {safePage} / {totalPages}
            </span>
            <Button
              variant="outline"
              size="sm"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            >
              Next
            </Button>
          </div>
        </div>
      </Card>

      {/* Detail Modal */}
      {modalRecord && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#202B3C]/55 p-4 backdrop-blur-[1px]"
          role="dialog"
          aria-modal="true"
        >
          <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] shadow-2xl">
            <div className="flex items-center justify-between border-b border-[#D5DCE4] px-5 py-4">
              <div>
                <h3 className="font-mono text-sm font-bold text-[#202B3C]">
                  {modalRecord.waferId} — Inspection Record
                </h3>
                <p className="text-xs text-[#5A6779]">
                  {modalRecord.lotId} · {modalRecord.fabLine} · {formatDateTime(modalRecord.timestamp)}
                </p>
              </div>
              <button
                onClick={() => setModalRecord(null)}
                className="rounded-lg p-1.5 text-[#5A6779] hover:bg-[#E9EDF2] hover:text-[#202B3C]"
                aria-label="Close modal"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 gap-5 p-5 sm:grid-cols-2">
              <div className="relative flex aspect-square items-center justify-center overflow-hidden rounded-xl bg-[#202B3C] p-4">
                <img
                  src={
                    modalRecord.anomalyOverlayUrl ||
                    modalRecord.gradcamOverlayUrl ||
                    modalRecord.imageDataUrl
                  }
                  alt={modalRecord.waferId}
                  className="max-h-full max-w-full rounded object-contain"
                />
              </div>

              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white p-3">
                  <span className="text-[#5A6779]">Predicted Class</span>
                  <span className="font-bold text-[#202B3C]">{modalRecord.predictedClass}</span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white p-3">
                  <span className="text-[#5A6779]">Confidence</span>
                  <span className="font-mono font-bold text-[#5279C7]">
                    {formatConfidencePercent(modalRecord.confidence, modalRecord.confidenceAvailable)}
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white p-3">
                  <span className="text-[#5A6779]">Severity & Status</span>
                  <div className="flex items-center gap-1.5">
                    <SeverityBadge severity={modalRecord.severity} />
                    <StatusBadge status={modalRecord.status} />
                  </div>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white p-3">
                  <span className="text-[#5A6779]">Model &amp; Latency</span>
                  <span className="font-mono text-[11px] text-[#202B3C]">
                    {modalRecord.inspectionMode === 'anomaly'
                      ? modalRecord.anomalyArchitecture ?? 'PatchCore'
                      : modalRecord.inspectionMode === 'complete'
                      ? 'ResNet18 + PatchCore'
                      : modalRecord.modelArchitecture ?? 'ResNet18'}{' '}
                    ({modalRecord.processingTime.toFixed(3)}s)
                  </span>
                </div>
                {modalRecord.anomalyStatus && (
                  <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white p-3">
                    <span className="text-[#5A6779]">PatchCore Score</span>
                    <span className="font-mono font-semibold text-[#9A6F32]">
                      {modalRecord.anomalyStatus} ({modalRecord.anomalyScore.toFixed(4)})
                    </span>
                  </div>
                )}
                <div className="flex items-center justify-between rounded-lg border border-[#D5DCE4] bg-white p-3">
                  <span className="text-[#5A6779]">File Info</span>
                  <span className="font-mono text-[11px] text-[#202B3C]">
                    {modalRecord.imageWidth}×{modalRecord.imageHeight} ·{' '}
                    {formatBytes(modalRecord.fileSize)}
                  </span>
                </div>
                {modalRecord.notes && (
                  <div className="rounded-lg border border-[#D5DCE4] bg-white p-3">
                    <p className="font-semibold text-[#202B3C]">Notes</p>
                    <p className="mt-1 text-[#5A6779]">{modalRecord.notes}</p>
                  </div>
                )}
              </div>
            </div>

            <div className="flex justify-end gap-2 border-t border-[#D5DCE4] px-5 py-3.5">
              <Button variant="outline" size="sm" onClick={() => setModalRecord(null)}>
                Close
              </Button>
              <Button variant="primary" size="sm" onClick={() => handleReopen(modalRecord)}>
                <ExternalLink className="h-3.5 w-3.5" />
                Reopen in Inspection Workspace
              </Button>
            </div>
          </div>
        </div>
      )}

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete Inspection Record?"
        description={`This will permanently remove wafer "${deleteTarget?.waferId}" and its saved Grad-CAM files from the SQLite backend.`}
        confirmLabel="Delete Record"
        onConfirm={() => void confirmDelete()}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  );
}
