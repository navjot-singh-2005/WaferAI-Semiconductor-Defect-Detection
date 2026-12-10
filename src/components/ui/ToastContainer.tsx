import { AnimatePresence, motion } from 'framer-motion';
import { AlertCircle, CheckCircle2, Info, AlertTriangle, X } from 'lucide-react';
import { useWaferStore } from '@/store/useWaferStore';
import { ToastItem } from '@/types/wafer';

const ICONS: Record<ToastItem['variant'], React.ReactNode> = {
  info: <Info className="h-4 w-4 text-[#2563EB]" />,
  success: <CheckCircle2 className="h-4 w-4 text-[#0D9488]" />,
  warning: <AlertTriangle className="h-4 w-4 text-[#F59E0B]" />,
  error: <AlertCircle className="h-4 w-4 text-[#DC2626]" />,
};

export function ToastContainer() {
  const toasts = useWaferStore((s) => s.toasts);
  const dismissToast = useWaferStore((s) => s.dismissToast);

  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2">
      <AnimatePresence>
        {toasts.map((toast) => (
          <motion.div
            key={toast.id}
            initial={{ opacity: 0, y: 12, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.96 }}
            transition={{ duration: 0.18 }}
            className="pointer-events-auto flex items-start gap-3 rounded-xl border border-[#E2E8F0] bg-white p-3.5 shadow-lg"
          >
            <div className="mt-0.5 shrink-0">{ICONS[toast.variant]}</div>
            <div className="min-w-0 flex-1">
              <p className="text-xs font-semibold text-[#1E293B]">{toast.title}</p>
              {toast.description && (
                <p className="mt-0.5 text-xs text-[#64748B]">{toast.description}</p>
              )}
            </div>
            <button
              onClick={() => dismissToast(toast.id)}
              className="rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
              aria-label="Dismiss notification"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
