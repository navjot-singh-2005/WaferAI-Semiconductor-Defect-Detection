import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import {
  AppSettings,
  BackendConnectionState,
  InspectionRecord,
  ToastItem,
} from '@/types/wafer';
import {
  checkBackendHealth,
  clearBackendHistory,
  deleteBackendHistoryRecord,
  fetchInspectionHistory,
} from '@/services/api';

const DEFAULT_SETTINGS: AppSettings = {
  userName: 'Dr. Elena Vance',
  userRole: 'Principal Yield Engineer',
  userEmail: 'e.vance@waferai-fab.io',
  fabFacility: 'Fab 12 — 300mm Advanced Logic',
  confidenceThreshold: 0.85,
  anomalyThreshold: 0.50,
  selectedModel: 'mobilenet_v3_large',
  apiBaseUrl: 'http://127.0.0.1:8000',
  preferDemoFallback: false,
  autoSaveHistory: true,
};

interface WaferStoreState {
  sidebarCollapsed: boolean;
  setSidebarCollapsed: (collapsed: boolean) => void;
  toggleSidebar: () => void;

  settings: AppSettings;
  updateSettings: (patch: Partial<AppSettings>) => void;

  backendStatus: BackendConnectionState;
  backendLatencyMs: number | null;
  backendMessage: string;
  modelLoaded: boolean;
  trainingStatus: string;
  modelArchitecture: string | null;
  modelVersion: string | null;
  anomalyModelLoaded: boolean;
  anomalyTrainingStatus: string;
  anomalyArchitecture: string | null;
  anomalyModelVersion: string | null;
  deviceType: string;

  refreshBackendStatus: () => Promise<void>;
  syncHistoryFromBackend: () => Promise<void>;

  history: InspectionRecord[];
  historyLoading: boolean;
  addInspection: (record: InspectionRecord) => void;
  deleteInspection: (id: string) => Promise<void>;
  clearHistory: () => Promise<void>;

  reopenedInspection: InspectionRecord | null;
  setReopenedInspection: (record: InspectionRecord | null) => void;

  toasts: ToastItem[];
  pushToast: (toast: Omit<ToastItem, 'id'>) => void;
  dismissToast: (id: string) => void;
}

export const useWaferStore = create<WaferStoreState>()(
  persist(
    (set, get) => ({
      sidebarCollapsed: false,
      setSidebarCollapsed: (collapsed) => set({ sidebarCollapsed: collapsed }),
      toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),

      settings: DEFAULT_SETTINGS,
      updateSettings: (patch) =>
        set((s) => ({ settings: { ...s.settings, ...patch } })),

      backendStatus: 'checking',
      backendLatencyMs: null,
      backendMessage: 'Checking FastAPI backend connection...',
      modelLoaded: false,
      trainingStatus: 'untrained',
      modelArchitecture: null,
      modelVersion: null,
      anomalyModelLoaded: false,
      anomalyTrainingStatus: 'untrained',
      anomalyArchitecture: null,
      anomalyModelVersion: null,
      deviceType: 'cpu',

      refreshBackendStatus: async () => {
        const apiUrl = get().settings.apiBaseUrl;
        set({ backendStatus: 'checking' });
        const res = await checkBackendHealth(apiUrl);

        if (!res.ok || !res.health) {
          set({
            backendStatus: 'disconnected',
            backendLatencyMs: res.latencyMs,
            backendMessage: res.message,
            modelLoaded: false,
            trainingStatus: 'unavailable',
            modelArchitecture: null,
            modelVersion: null,
            anomalyModelLoaded: false,
            anomalyTrainingStatus: 'unavailable',
            anomalyArchitecture: null,
            anomalyModelVersion: null,
          });
          return;
        }

        const h = res.health;
        const anyLoaded = h.model_loaded || h.anomaly_model_loaded;
        set({
          backendStatus: anyLoaded ? 'connected' : 'untrained',
          backendLatencyMs: res.latencyMs,
          backendMessage: h.message,
          modelLoaded: h.model_loaded,
          trainingStatus: h.training_status,
          modelArchitecture: h.model_architecture ?? null,
          modelVersion: h.model_version ?? null,
          anomalyModelLoaded: h.anomaly_model_loaded,
          anomalyTrainingStatus: h.anomaly_training_status,
          anomalyArchitecture: h.anomaly_architecture ?? null,
          anomalyModelVersion: h.anomaly_model_version ?? null,
          deviceType: h.device || 'cpu',
        });

        await get().syncHistoryFromBackend();
      },

      syncHistoryFromBackend: async () => {
        const apiUrl = get().settings.apiBaseUrl;
        set({ historyLoading: true });
        try {
          const records = await fetchInspectionHistory(apiUrl, 200);
          set({ history: records, historyLoading: false });
        } catch {
          set({ historyLoading: false });
        }
      },

      history: [],
      historyLoading: false,
      addInspection: (record) =>
        set((s) => ({
          history: [record, ...s.history.filter((x) => x.id !== record.id)],
        })),

      deleteInspection: async (id) => {
        const state = get();
        if (state.backendStatus === 'connected' || state.backendStatus === 'untrained') {
          await deleteBackendHistoryRecord(state.settings.apiBaseUrl, id);
        }
        set((s) => ({ history: s.history.filter((item) => item.id !== id) }));
      },

      clearHistory: async () => {
        const state = get();
        if (state.backendStatus === 'connected' || state.backendStatus === 'untrained') {
          await clearBackendHistory(state.settings.apiBaseUrl);
        }
        set({ history: [] });
      },

      reopenedInspection: null,
      setReopenedInspection: (record) => set({ reopenedInspection: record }),

      toasts: [],
      pushToast: (toast) => {
        const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        set((s) => ({ toasts: [...s.toasts.slice(-3), { ...toast, id }] }));
        window.setTimeout(() => {
          get().dismissToast(id);
        }, 4200);
      },
      dismissToast: (id) =>
        set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
    }),
    {
      name: 'waferai-storage-v3',
      partialize: (state) => ({
        sidebarCollapsed: state.sidebarCollapsed,
        settings: state.settings,
      }),
    }
  )
);
