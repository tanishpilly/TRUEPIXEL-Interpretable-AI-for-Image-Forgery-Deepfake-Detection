import React from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  HelpCircle,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import type { PageId } from '../types/forensics';

/**
 * Refined geometric TRUEPIXEL brand mark:
 * 3x3 pixel matrix with one isolated copper inspection pixel & verification notch.
 */
export function TruePixelMark({ size = 32, className = '' }: { size?: number; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`shrink-0 ${className}`}
      aria-label="TRUEPIXEL mark"
    >
      <rect x="0.75" y="0.75" width="30.5" height="30.5" rx="2" fill="#171512" stroke="#3C3731" strokeWidth="1" />
      {/* Corner registration hairlines */}
      <path d="M4 8V4H8" stroke="#C96A3A" strokeWidth="1.2" />
      <path d="M24 28H28V24" stroke="#C96A3A" strokeWidth="1.2" />
      {/* 3x3 pixel verification grid */}
      <rect x="8.5" y="8.5" width="4" height="4" fill="#F2EFE9" />
      <rect x="14" y="8.5" width="4" height="4" fill="#F2EFE9" fillOpacity="0.82" />
      <rect x="19.5" y="8.5" width="4" height="4" fill="#C96A3A" />
      <rect x="8.5" y="14" width="4" height="4" fill="#F2EFE9" fillOpacity="0.72" />
      <rect x="14" y="14" width="4" height="4" fill="#F2EFE9" />
      <rect x="19.5" y="14" width="4" height="4" fill="#70695F" fillOpacity="0.65" />
      <rect x="8.5" y="19.5" width="4" height="4" fill="#70695F" fillOpacity="0.45" />
      <rect x="14" y="19.5" width="4" height="4" fill="#F2EFE9" fillOpacity="0.72" />
      <rect x="19.5" y="19.5" width="4" height="4" fill="#F2EFE9" />
    </svg>
  );
}

export function verdictBadgeClass(verdict: string): string {
  const v = (verdict || '').toLowerCase();
  if (v.includes('real image') || v.includes('authentic')) return 'verdict-badge-authentic';
  if (v.includes('ai-generated')) return 'verdict-badge-ai';
  if (v.includes('manipulated')) return 'verdict-badge-manipulated';
  return 'verdict-badge-inconclusive';
}

export function VerdictBadge({ verdict, large = false }: { verdict: string; large?: boolean }) {
  const v = (verdict || '').toLowerCase();
  const Icon =
    v.includes('real image') || v.includes('authentic')
      ? ShieldCheck
      : v.includes('ai-generated')
        ? Bot
        : v.includes('manipulated')
          ? ShieldAlert
          : HelpCircle;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-[3px] font-mono uppercase tracking-[0.08em] font-medium ${verdictBadgeClass(verdict)} ${
        large ? 'px-3.5 py-2 text-xs' : 'px-2 py-0.5 text-[10px]'
      }`}
    >
      <Icon className={large ? 'w-3.5 h-3.5 shrink-0' : 'w-3 h-3 shrink-0'} />
      <span>{verdict}</span>
    </span>
  );
}

export function IndicatorPill({ level }: { level: string }) {
  const styles: Record<string, string> = {
    low: 'bg-[#5E8F6E]/10 text-[#9CC7A8] border-[#6F9E7E]/35',
    moderate: 'bg-[#C48F3F]/10 text-[#E0BC7A] border-[#C48F3F]/35',
    elevated: 'bg-[#B84A4A]/10 text-[#E09393] border-[#B84A4A]/40',
    info: 'bg-[#C96A3A]/10 text-[#DF946E] border-[#C96A3A]/35',
    unavailable: 'bg-[#2A2723]/50 text-[#9E978C] border-[#3C3731]',
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-[2px] text-[9.5px] font-mono uppercase tracking-[0.1em] border ${
        styles[level] || styles.info
      }`}
    >
      {level}
    </span>
  );
}

export function StatCard({
  label,
  value,
  sub,
  accent = 'violet',
  icon,
}: {
  label: string;
  value: string | number;
  sub?: string;
  accent?: 'violet' | 'cyan' | 'emerald' | 'amber' | 'rose';
  icon?: React.ReactNode;
}) {
  // Mapped cleanly to the restrained Swiss graphite/copper/verdict palette
  const topBorder: Record<string, string> = {
    violet: 'border-t-[#C96A3A]',
    cyan: 'border-t-[#A39B90]',
    emerald: 'border-t-[#6F9E7E]',
    amber: 'border-t-[#C48F3F]',
    rose: 'border-t-[#B84F4F]',
  };
  const valCol: Record<string, string> = {
    violet: 'text-[#F2EFE9]',
    cyan: 'text-[#F2EFE9]',
    emerald: 'text-[#9CC7A8]',
    amber: 'text-[#E0BC7A]',
    rose: 'text-[#E09393]',
  };
  return (
    <div className={`lab-panel border-t-2 ${topBorder[accent]} p-4 flex flex-col justify-between`}>
      <div className="flex items-center justify-between gap-2 mb-3">
        <span className="text-[10px] font-mono uppercase tracking-[0.14em] text-[#9E978C] leading-tight">
          {label}
        </span>
        {icon && <span className="text-[#70695F] shrink-0">{icon}</span>}
      </div>
      <div>
        <div className={`text-2xl font-semibold font-mono tracking-tight leading-none ${valCol[accent]}`}>
          {value}
        </div>
        {sub && <div className="text-[11px] text-[#8E877D] mt-2 leading-snug">{sub}</div>}
      </div>
    </div>
  );
}

export function SectionHeader({
  eyebrow,
  title,
  subtitle,
  action,
}: {
  eyebrow?: string;
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-[#2A2723]">
      <div className="space-y-1.5">
        {eyebrow && (
          <div className="inline-flex items-center gap-2 text-[10px] font-mono uppercase tracking-[0.22em] text-[#C96A3A]">
            <span className="w-4 h-px bg-[#C96A3A]" />
            <span>{eyebrow}</span>
          </div>
        )}
        <h1 className="text-2xl lg:text-[30px] font-semibold text-[#F2EFE9] tracking-[-0.02em] leading-[1.15]">
          {title}
        </h1>
        {subtitle && (
          <p className="text-[13px] text-[#A39B90] max-w-3xl leading-relaxed pt-0.5">{subtitle}</p>
        )}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function EmptyInvestigationState({
  moduleName,
  onNavigate,
}: {
  moduleName: string;
  onNavigate: (p: PageId) => void;
}) {
  return (
    <div className="lab-panel p-10 md:p-12 max-w-xl mx-auto mt-10">
      <div className="flex items-start gap-4">
        <div className="w-11 h-11 rounded-[2px] bg-[#1E1B18] border border-[#3C3731] flex items-center justify-center shrink-0">
          <ScanSearch className="w-5 h-5 text-[#C96A3A]" />
        </div>
        <div className="space-y-3">
          <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
            NO ACTIVE SPECIMEN
          </div>
          <h2 className="text-lg font-semibold text-[#F2EFE9] tracking-tight">
            Load an investigation to inspect {moduleName}
          </h2>
          <p className="text-[13px] text-[#A39B90] leading-relaxed">
            Upload an image in the Image Scanner or reopen a stored case from Investigation History to inspect real backend measurements.
          </p>
          <div className="flex flex-wrap items-center gap-2.5 pt-2">
            <button
              onClick={() => onNavigate('scanner')}
              className="px-4 py-2 rounded-[2px] bg-[#C96A3A] hover:bg-[#D87A4A] text-[#11100E] text-xs font-semibold tracking-wide transition inline-flex items-center gap-1.5"
            >
              <CheckCircle2 className="w-3.5 h-3.5" /> Open Image Scanner
            </button>
            <button
              onClick={() => onNavigate('history')}
              className="px-4 py-2 rounded-[2px] bg-[#1E1B18] border border-[#3C3731] text-[#F2EFE9] text-xs font-medium hover:border-[#C96A3A]/60 transition"
            >
              Browse Archive
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export function InlineAlert({
  tone = 'error',
  children,
}: {
  tone?: 'error' | 'warn' | 'info';
  children: React.ReactNode;
}) {
  const cls =
    tone === 'error'
      ? 'bg-[#1F1514] border-[#B84F4F]/45 text-[#E5AAAA]'
      : tone === 'warn'
        ? 'bg-[#1D1811] border-[#C48F3F]/45 text-[#E3C68F]'
        : 'bg-[#1A1613] border-[#C96A3A]/40 text-[#E6B89D]';
  return (
    <div className={`rounded-[2px] border px-4 py-3 text-xs flex items-start gap-2.5 ${cls}`}>
      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
      <div className="leading-relaxed">{children}</div>
    </div>
  );
}
