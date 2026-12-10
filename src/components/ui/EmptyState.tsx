import React from 'react';
import { cn } from '@/utils/cn';

interface EmptyStateProps {
  icon: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
  className?: string;
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  className,
}: EmptyStateProps) {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center rounded-xl border border-dashed border-[#C5D0DE] bg-[#F7F8FA] px-6 py-12 text-center',
        className
      )}
    >
      <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-[#D5DCE4] bg-white text-[#5A6779]">
        {icon}
      </div>
      <h3 className="mt-3.5 text-sm font-semibold text-[#202B3C]">{title}</h3>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-[#5A6779]">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
