import React from 'react';
import { cn } from '@/utils/cn';

export function Card({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        'rounded-xl border border-[#D5DCE4] bg-[#F7F8FA] shadow-card transition-all duration-150 hover:border-[#BFC9D6] hover:shadow-[0_4px_14px_-4px_rgba(32,43,60,0.08)]',
        className
      )}
    >
      {children}
    </div>
  );
}

export function CardHeader({
  title,
  subtitle,
  action,
  className,
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        'flex flex-wrap items-start justify-between gap-3 border-b border-[#D5DCE4] px-5 py-4',
        className
      )}
    >
      <div>
        <h3 className="text-sm font-semibold text-[#202B3C]">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs text-[#5A6779]">{subtitle}</p>}
      </div>
      {action && <div className="flex items-center gap-2">{action}</div>}
    </div>
  );
}

export function CardContent({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return <div className={cn('p-5', className)}>{children}</div>;
}
