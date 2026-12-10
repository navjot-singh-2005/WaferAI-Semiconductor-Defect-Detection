import { cn } from '@/utils/cn';

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      className={cn('animate-pulse rounded-md bg-slate-200/75', className)}
      aria-hidden="true"
    />
  );
}

export function KpiSkeletonGrid({ count = 4 }: { count?: number }) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {Array.from({ length: count }).map((_, idx) => (
        <div
          key={idx}
          className="rounded-xl border border-[#E2E8F0] bg-white p-5 shadow-card"
        >
          <Skeleton className="h-3.5 w-28" />
          <Skeleton className="mt-3 h-7 w-20" />
          <Skeleton className="mt-4 h-3 w-36" />
        </div>
      ))}
    </div>
  );
}
