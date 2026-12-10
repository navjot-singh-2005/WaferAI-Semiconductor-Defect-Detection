import { AlertTriangle, Link2, WifiOff } from 'lucide-react';
import { Link } from 'react-router-dom';
import { useWaferStore } from '@/store/useWaferStore';

export function DemoBanner({
  context = 'Backend telemetry status',
  detail,
}: {
  context?: string;
  detail?: string;
}) {
  const backendStatus = useWaferStore((s) => s.backendStatus);
  const backendMessage = useWaferStore((s) => s.backendMessage);

  if (backendStatus === 'connected') {
    return null;
  }

  if (backendStatus === 'untrained') {
    return (
      <div className="no-print flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#EAD3AD] bg-[#FBF5EA] px-4 py-2.5 text-xs text-[#7B5522]">
        <div className="flex items-center gap-2">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[#D6A45D]" />
          <span>
            <strong className="font-semibold">FastAPI Connected — Model Not Loaded:</strong>{' '}
            {backendMessage || 'Inspect deployed checkpoint configuration in Model Registry.'}
          </span>
        </div>
        <Link
          to="/models"
          className="inline-flex items-center gap-1 font-semibold text-[#5279C7] hover:underline"
        >
          Model Registry
        </Link>
      </div>
    );
  }

  return (
    <div className="no-print flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#ECC5C9] bg-[#FBEFF0] px-4 py-2.5 text-xs text-[#7F323A]">
      <div className="flex items-center gap-2">
        <WifiOff className="h-3.5 w-3.5 shrink-0 text-[#D46F78]" />
        <span>
          <strong className="font-semibold">Backend Unavailable:</strong> {context}.{' '}
          <span className="text-[#8E424A]">
            {detail ?? 'Start FastAPI (`uvicorn app.main:app --port 8000`) or configure URL in Settings.'}
          </span>
        </span>
      </div>
      <Link
        to="/settings"
        className="inline-flex items-center gap-1 font-semibold text-[#5279C7] hover:underline"
      >
        <Link2 className="h-3 w-3" />
        Configure API
      </Link>
    </div>
  );
}
