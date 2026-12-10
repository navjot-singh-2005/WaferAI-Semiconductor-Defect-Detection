import { useState } from 'react';
import {
  CheckCircle2,
  Database,
  Save,
  Server,
  Sliders,
  Trash2,
  User,
  Wifi,
  WifiOff,
  AlertTriangle,
  Monitor,
} from 'lucide-react';
import { useWaferStore } from '@/store/useWaferStore';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card, CardContent, CardHeader } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import { ConfirmDialog } from '@/components/ui/ConfirmDialog';
import { AppSettings } from '@/types/wafer';
import { cn } from '@/utils/cn';

export function SettingsPage() {
  const settings = useWaferStore((s) => s.settings);
  const updateSettings = useWaferStore((s) => s.updateSettings);
  const backendStatus = useWaferStore((s) => s.backendStatus);
  const backendLatencyMs = useWaferStore((s) => s.backendLatencyMs);
  const backendMessage = useWaferStore((s) => s.backendMessage);
  const modelArchitecture = useWaferStore((s) => s.modelArchitecture);
  const modelVersion = useWaferStore((s) => s.modelVersion);
  const anomalyModelLoaded = useWaferStore((s) => s.anomalyModelLoaded);
  const anomalyArchitecture = useWaferStore((s) => s.anomalyArchitecture);
  const deviceType = useWaferStore((s) => s.deviceType);
  const sidebarCollapsed = useWaferStore((s) => s.sidebarCollapsed);
  const setSidebarCollapsed = useWaferStore((s) => s.setSidebarCollapsed);
  const refreshBackendStatus = useWaferStore((s) => s.refreshBackendStatus);
  const clearHistory = useWaferStore((s) => s.clearHistory);
  const historyCount = useWaferStore((s) => s.history.length);
  const pushToast = useWaferStore((s) => s.pushToast);

  const [draft, setDraft] = useState<AppSettings>(settings);
  const [testingConn, setTestingConn] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    updateSettings(draft);
    pushToast({
      title: 'Settings saved',
      description: 'Operator profile, thresholds, and FastAPI URL updated.',
      variant: 'success',
    });
  };

  const handleTestConnection = async () => {
    updateSettings({ apiBaseUrl: draft.apiBaseUrl });
    setTestingConn(true);
    await refreshBackendStatus();
    const state = useWaferStore.getState();
    if (state.backendStatus === 'connected') {
      pushToast({
        title: 'FastAPI + Model Connected',
        description: `${state.modelArchitecture} ready on ${state.deviceType.toUpperCase()} (${state.backendLatencyMs ?? 0} ms)`,
        variant: 'success',
      });
    } else if (state.backendStatus === 'untrained') {
      pushToast({
        title: 'FastAPI Online — Checkpoint Missing',
        description: state.backendMessage,
        variant: 'warning',
      });
    } else {
      pushToast({
        title: 'Backend Unreachable',
        description: state.backendMessage,
        variant: 'error',
      });
    }
    setTestingConn(false);
  };

  return (
    <form onSubmit={handleSave} className="space-y-5">
      <PageHeader
        title="Platform Settings"
        description="Configure application preferences, inspection thresholds, model behavior, display settings, and system connectivity."
        actions={
          <Button type="submit" variant="primary" size="sm">
            <Save className="h-3.5 w-3.5" />
            Save Changes
          </Button>
        }
      />

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <CardHeader
            title="Application Preferences"
            subtitle="Operator identity and fab facility metadata attached to reports"
            action={<User className="h-4 w-4 text-[#64748B]" />}
          />
          <CardContent className="space-y-3.5">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-[#64748B]">Operator Name</label>
                <input
                  type="text"
                  value={draft.userName}
                  onChange={(e) => setDraft({ ...draft, userName: e.target.value })}
                  className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-[#5A6779]">Role / Title</label>
                <input
                  type="text"
                  value={draft.userRole}
                  onChange={(e) => setDraft({ ...draft, userRole: e.target.value })}
                  className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                />
              </div>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-[#5A6779]">Email</label>
                <input
                  type="email"
                  value={draft.userEmail}
                  onChange={(e) => setDraft({ ...draft, userEmail: e.target.value })}
                  className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-[#5A6779]">Fab Facility</label>
                <input
                  type="text"
                  value={draft.fabFacility}
                  onChange={(e) => setDraft({ ...draft, fabFacility: e.target.value })}
                  className="mt-1 h-9 w-full rounded-lg border border-[#D5DCE4] bg-white px-3 text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                />
              </div>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-6">
          <CardHeader
            title="Model &amp; Inspection Settings"
            subtitle="Active inference pipeline thresholds and display preferences"
            action={<Sliders className="h-4 w-4 text-[#64748B]" />}
          />
          <CardContent className="space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-lg border border-[#D5DCE4] bg-white p-3 text-xs">
                <p className="text-[11px] font-medium text-[#5A6779]">Classification Engine</p>
                <p className="mt-1 font-mono font-semibold text-[#202B3C]">
                  {modelArchitecture ?? 'resnet18_wm811k_1ch'}
                </p>
                <p className="mt-0.5 text-[11px] text-[#5A6779]">9 WM-811K classes · Grad-CAM</p>
              </div>
              <div className="rounded-lg border border-[#D5DCE4] bg-white p-3 text-xs">
                <p className="text-[11px] font-medium text-[#5A6779]">Anomaly Engine</p>
                <p className="mt-1 font-mono font-semibold text-[#202B3C]">
                  {anomalyArchitecture ?? 'PatchCore (wide_resnet50_2)'}
                </p>
                <p className="mt-0.5 text-[11px] text-[#5A6779]">
                  Calibrated threshold active in Anomaly workspace
                </p>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#202B3C]">
                  ResNet18 Review Confidence Threshold
                </span>
                <span className="font-mono font-bold text-[#5279C7]">
                  {(draft.confidenceThreshold * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={0.99}
                step={0.01}
                value={draft.confidenceThreshold}
                onChange={(e) =>
                  setDraft({ ...draft, confidenceThreshold: Number(e.target.value) })
                }
                className="mt-2 h-1.5 w-full cursor-pointer accent-[#5279C7]"
              />
              <p className="mt-1 text-[11px] text-[#5A6779]">
                Predictions below this confidence trigger Review Required status on classification runs.
              </p>
            </div>

            <div className="border-t border-[#D5DCE4] pt-3">
              <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[#5A6779]">
                Display Preferences
              </p>
              <label className="flex cursor-pointer items-center justify-between rounded-lg border border-[#D5DCE4] bg-white px-3 py-2.5 text-xs">
                <span className="flex items-center gap-2 font-medium text-[#202B3C]">
                  <Monitor className="h-3.5 w-3.5 text-[#5A6779]" />
                  Compact Sidebar Navigation
                </span>
                <input
                  type="checkbox"
                  checked={sidebarCollapsed}
                  onChange={(e) => setSidebarCollapsed(e.target.checked)}
                  className="h-4 w-4 accent-[#5279C7]"
                />
              </label>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader
            title="System Information & API Connection"
            subtitle="Live inference, Grad-CAM explainability, and SQLite persistence"
            action={
              <Badge
                variant={
                  backendStatus === 'connected'
                    ? 'secondary'
                    : backendStatus === 'untrained'
                    ? 'warning'
                    : 'critical'
                }
              >
                {backendStatus === 'connected'
                  ? 'Live Model Ready'
                  : backendStatus === 'untrained'
                  ? 'API Online · Untrained'
                  : 'Offline'}
              </Badge>
            }
          />
          <CardContent className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-[#64748B]">API Base URL</label>
              <div className="mt-1 flex flex-wrap gap-2">
                <input
                  type="url"
                  value={draft.apiBaseUrl}
                  onChange={(e) => setDraft({ ...draft, apiBaseUrl: e.target.value })}
                  placeholder="http://localhost:8000"
                  className="h-9 min-w-[240px] flex-1 rounded-lg border border-[#D5DCE4] bg-white px-3 font-mono text-xs text-[#202B3C] focus:border-[#5279C7] focus:outline-none focus:ring-2 focus:ring-[#5279C7]/20"
                />
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => void handleTestConnection()}
                  disabled={testingConn}
                >
                  <Server className="h-3.5 w-3.5" />
                  {testingConn ? 'Testing...' : 'Test Connection'}
                </Button>
              </div>
            </div>

            <div
              className={cn(
                'flex items-start gap-3 rounded-lg border p-3 text-xs',
                backendStatus === 'connected'
                  ? 'border-[#C6E5DF] bg-[#EEF7F5] text-[#2F6E65]'
                  : backendStatus === 'untrained'
                  ? 'border-[#EAD3AD] bg-[#FBF5EA] text-[#8E652A]'
                  : 'border-[#ECC5C9] bg-[#FBEFF0] text-[#7F323A]'
              )}
            >
              {backendStatus === 'connected' ? (
                <Wifi className="mt-0.5 h-4 w-4 shrink-0 text-[#54A69A]" />
              ) : backendStatus === 'untrained' ? (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#D6A45D]" />
              ) : (
                <WifiOff className="mt-0.5 h-4 w-4 shrink-0 text-[#D46F78]" />
              )}
              <div>
                <p className="font-semibold">
                  {backendStatus === 'connected'
                    ? `Model Ready: ${modelArchitecture} (${modelVersion}) on ${deviceType.toUpperCase()}`
                    : backendStatus === 'untrained'
                    ? 'FastAPI Server Online — Trained Checkpoint Required'
                    : 'FastAPI Server Unreachable'}
                  {backendLatencyMs !== null ? ` · ${backendLatencyMs} ms` : ''}
                </p>
                <p className="mt-0.5 opacity-90">{backendMessage}</p>
                <div className="mt-2 flex flex-wrap gap-2 text-[11px]">
                  <Badge variant="outline">{modelArchitecture ?? 'ResNet18'}</Badge>
                  <Badge variant={anomalyModelLoaded ? 'secondary' : 'outline'}>
                    {anomalyArchitecture ?? 'PatchCore'}
                  </Badge>
                </div>
              </div>
            </div>

            <div className="rounded-lg border border-[#303E52] bg-[#202B3C] p-3 font-mono text-[11px] text-[#CBD5E1]">
              <p className="text-slate-400">// Connected FastAPI v1 Endpoints</p>
              <pre className="mt-1 overflow-x-auto leading-relaxed">
{`POST /api/v1/predict
POST /api/v1/batch-predict
POST /api/v1/anomaly/predict
POST /api/v1/inspection/complete
GET  /api/v1/health
GET  /api/v1/model/info
GET  /api/v1/anomaly/model-info
GET  /api/v1/history`}
              </pre>
            </div>
          </CardContent>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader
            title="SQLite Database Management"
            subtitle="Manage persisted inspection records"
            action={<Database className="h-4 w-4 text-[#64748B]" />}
          />
          <CardContent className="space-y-4">
            <div className="rounded-lg border border-[#D5DCE4] bg-white p-4 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[#5A6779]">Persisted Inspection Records</span>
                <span className="font-mono text-sm font-bold text-[#202B3C]">{historyCount}</span>
              </div>
              <p className="mt-1.5 text-[#5A6779]">
                Records and Grad-CAM outputs are stored in SQLite (`backend/artifacts/waferai.db`).
              </p>
            </div>

            <Button
              type="button"
              variant="outline"
              className="w-full justify-start text-[#B24C56] hover:bg-[#FBEFF0] hover:text-[#B24C56]"
              onClick={() => setConfirmClearOpen(true)}
            >
              <Trash2 className="h-4 w-4" />
              Clear All SQLite Inspection History
            </Button>

            <div className="flex items-center gap-2 pt-2 text-[11px] text-[#5A6779]">
              <CheckCircle2 className="h-3.5 w-3.5 text-[#54A69A]" />
              <span>All predictions and metrics strictly reflect actual backend state.</span>
            </div>
          </CardContent>
        </Card>
      </div>

      <ConfirmDialog
        open={confirmClearOpen}
        title="Clear All Inspection History?"
        description="This will permanently delete all persisted inspection rows and Grad-CAM image outputs from the SQLite backend."
        confirmLabel="Clear History"
        onConfirm={async () => {
          try {
            await clearHistory();
            pushToast({
              title: 'History cleared',
              description: 'All SQLite inspection records deleted.',
              variant: 'info',
            });
          } catch (err) {
            pushToast({
              title: 'Clear failed',
              description: err instanceof Error ? err.message : 'Failed to clear history.',
              variant: 'error',
            });
          } finally {
            setConfirmClearOpen(false);
          }
        }}
        onCancel={() => setConfirmClearOpen(false)}
      />
    </form>
  );
}
