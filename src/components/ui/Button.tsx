import React from 'react';
import { cn } from '@/utils/cn';

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'outline' | 'ghost' | 'danger';
  size?: 'sm' | 'md' | 'lg';
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = 'primary', size = 'md', children, ...props }, ref) => {
    const variants = {
      primary:
        'bg-[#5279C7] text-white hover:bg-[#4165B0] shadow-sm border border-[#5279C7] disabled:opacity-50',
      secondary:
        'bg-[#54A69A] text-white hover:bg-[#468E83] shadow-sm border border-[#54A69A] disabled:opacity-50',
      outline:
        'bg-[#F7F8FA] text-[#202B3C] border border-[#D5DCE4] hover:bg-white hover:border-[#B8C4D2] disabled:opacity-50',
      ghost:
        'bg-transparent text-[#5A6779] hover:text-[#202B3C] hover:bg-[#E9EDF2] disabled:opacity-50',
      danger:
        'bg-[#D46F78] text-white hover:bg-[#C05B64] shadow-sm border border-[#D46F78] disabled:opacity-50',
    };

    const sizes = {
      sm: 'h-8 px-3 text-xs rounded-md',
      md: 'h-9 px-4 text-sm rounded-lg',
      lg: 'h-10 px-5 text-sm rounded-lg',
    };

    return (
      <button
        ref={ref}
        className={cn(
          'inline-flex items-center justify-center gap-2 font-medium transition-all active:scale-[0.99] focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/40 disabled:pointer-events-none',
          variants[variant],
          sizes[size],
          className
        )}
        {...props}
      >
        {children}
      </button>
    );
  }
);

Button.displayName = 'Button';
