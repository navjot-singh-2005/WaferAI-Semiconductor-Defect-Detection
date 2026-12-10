import React from 'react';
import { cn } from '@/utils/cn';
import { DefectSeverity, InspectionStatus } from '@/types/wafer';

type BadgeVariant =
  | 'default'
  | 'primary'
  | 'secondary'
  | 'success'
  | 'warning'
  | 'critical'
  | 'outline';

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  default: 'bg-[#E9EDF2] text-[#303E52] border-[#D5DCE4]',
  primary: 'bg-[#EEF3FA] text-[#4165B0] border-[#C9D7EE]',
  secondary: 'bg-[#EEF7F5] text-[#3E857B] border-[#C6E5DF]',
  success: 'bg-[#EEF7F5] text-[#3E857B] border-[#C6E5DF]',
  warning: 'bg-[#FBF5EA] text-[#9A6F32] border-[#EAD3AD]',
  critical: 'bg-[#FBEFF0] text-[#B24C56] border-[#ECC5C9]',
  outline: 'bg-[#F7F8FA] text-[#5A6779] border-[#D5DCE4]',
};

export function Badge({
  children,
  variant = 'default',
  className,
}: {
  children: React.ReactNode;
  variant?: BadgeVariant;
  className?: string;
}) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium leading-tight',
        VARIANT_CLASSES[variant],
        className
      )}
    >
      {children}
    </span>
  );
}

export function SeverityBadge({ severity }: { severity: DefectSeverity }) {
  const map: Record<DefectSeverity, BadgeVariant> = {
    Low: 'secondary',
    Medium: 'warning',
    High: 'warning',
    Critical: 'critical',
  };
  return <Badge variant={map[severity]}>{severity}</Badge>;
}

export function StatusBadge({ status }: { status: InspectionStatus }) {
  const map: Record<InspectionStatus, { variant: BadgeVariant; dot: string }> = {
    Passed: { variant: 'secondary', dot: 'bg-[#54A69A]' },
    'Review Required': { variant: 'warning', dot: 'bg-[#D6A45D]' },
    Failed: { variant: 'critical', dot: 'bg-[#D46F78]' },
    Cancelled: { variant: 'default', dot: 'bg-[#8A97A8]' },
  };
  const cfg = map[status];
  return (
    <Badge variant={cfg.variant}>
      <span className={cn('h-1.5 w-1.5 rounded-full', cfg.dot)} />
      {status}
    </Badge>
  );
}
