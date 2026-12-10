import { cn } from '@/utils/cn';

interface AnomalyScoreGaugeProps {
  score: number;
  threshold?: number | null;
  anomalyDetected?: boolean | null;
  className?: string;
}

export function AnomalyScoreGauge({
  score,
  threshold,
  anomalyDetected,
  className,
}: AnomalyScoreGaugeProps) {
  const hasThr = threshold != null && Number.isFinite(threshold) && threshold > 0;
  const maxRange = hasThr ? Math.max(threshold * 1.65, score * 1.15, 100) : Math.max(score * 1.25, 100);
  const thrPct = hasThr ? Math.min(92, Math.max(8, (threshold / maxRange) * 100)) : 50;
  const scorePct = Math.min(98, Math.max(2, (score / maxRange) * 100));
  const delta = hasThr ? score - threshold : null;

  return (
    <div
      className={cn(
        'rounded-xl border border-[#D5DCE4] bg-[#E9EDF2]/55 p-3.5 text-xs',
        className
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-[#202B3C]">Decision Boundary Position</span>
          {delta != null && (
            <span
              className={cn(
                'rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold',
                delta > 0 ? 'bg-[#FBEFF0] text-[#B24C56]' : 'bg-[#EEF7F5] text-[#3E857B]'
              )}
            >
              {delta > 0 ? `+${delta.toFixed(2)} above threshold` : `${delta.toFixed(2)} below threshold`}
            </span>
          )}
        </div>
        <div className="flex items-center gap-3 font-mono text-[11px] text-[#5A6779]">
          <span>
            Score <strong className="text-[#202B3C]">{score.toFixed(3)}</strong>
          </span>
          {hasThr && (
            <span>
              Thr <strong className="text-[#202B3C]">{threshold.toFixed(3)}</strong>
            </span>
          )}
        </div>
      </div>

      {/* Calibrated horizontal track */}
      <div className="relative mt-3 h-3 w-full overflow-visible rounded-full bg-[#D5DCE4]">
        {hasThr ? (
          <>
            <div
              className="absolute inset-y-0 left-0 rounded-l-full bg-[#54A69A]/30"
              style={{ width: `${thrPct}%` }}
            />
            <div
              className="absolute inset-y-0 right-0 rounded-r-full bg-[#D46F78]/25"
              style={{ left: `${thrPct}%` }}
            />
            {/* Calibrated threshold line */}
            <div
              className="absolute -top-1 -bottom-1 z-10 w-0.5 bg-[#202B3C]"
              style={{ left: `${thrPct}%` }}
              title={`Calibrated Threshold: ${threshold.toFixed(4)}`}
            />
          </>
        ) : (
          <div className="absolute inset-0 rounded-full bg-[#D6A45D]/25" />
        )}

        {/* Score pin */}
        <div
          className={cn(
            'absolute top-1/2 z-20 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow-md transition-all duration-300',
            anomalyDetected === true
              ? 'bg-[#D46F78]'
              : anomalyDetected === false
              ? 'bg-[#54A69A]'
              : 'bg-[#D6A45D]'
          )}
          style={{ left: `${scorePct}%` }}
        />
      </div>

      <div className="mt-2 flex items-center justify-between font-mono text-[10px] text-[#64748B]">
        <span>0 (Nominal)</span>
        {hasThr && <span>Boundary {threshold.toFixed(2)}</span>}
        <span>{Math.round(maxRange)}+</span>
      </div>
    </div>
  );
}
