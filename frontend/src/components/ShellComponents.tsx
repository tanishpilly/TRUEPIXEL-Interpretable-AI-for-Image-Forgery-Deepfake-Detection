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

export function verdictBadgeClass(verdict: string): string {
  const v = (verdict || '').toLowerCase();
  if (v.includes('real image') || v.includes('authentic')) return 'verdict-badge-authentic';
  if (v.includes('ai-generated')) return 'verdict-badge-ai';
  if (v.includes('manipulated')) return 'verdict-badge-manipulated';
  return 'verdict-badge-inconclusive';
}

export function VerdictBadge({ verdict, large = false }: { verdict: string; large?: boolean }) {
  const v = (verdict || '').toLowerCase();
  const Icon = v.includes('real image') || v.includes('authentic')
    ? ShieldCheck
    : v.includes('ai-generated')
      ? Bot
      : v.includes('manipulated')
        ? ShieldAlert
        : HelpCircle;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full font-semibold tracking-wide ${verdictBadgeClass(verdict)} ${
        large ? 'px-4 py-1.5 text-sm' : 'px-2.5 py-0.5 text-[11px]'
      }`}
    >
      <Icon className={large ? 'w-4 h-4 shrink-0' : 'w-3.5 h-3.5 shrink-0'} />
      <span>{verdict}</span>
    </span>
  );
}

export function IndicatorPill({ level }: { level: string }) {
  const styles: Record<string, string> = {
    low: 'bg-emerald-500/12 text-emerald-300 border-emerald-500/30',
    moderate: 'bg-amber-500/12 text-amber-300 border-amber-500/30',
    elevated: 'bg-rose-500/12 text-rose-300 border-rose-500/35',
    info: 'bg-cyan-500/12 text-cyan-300 border-cyan-500/30',
    unavailable: 'bg-slate-600/20 text-slate-400 border-slate-500/30',
  };
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono uppercase tracking-wider border ${styles[level] || styles.info}`}>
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
  const ring: Record<string, string> = {
    violet: 'border-violet-500/20 hover:border-violet-400/45',
    cyan: 'border-cyan-500/20 hover:border-cyan-400/45',
    emerald: 'border-emerald-500/20 hover:border-emerald-400/45',
    amber: 'border-amber-500/20 hover:border-amber-400/45',
    rose: 'border-rose-500/20 hover:border-rose-400/45',
  };
  const valCol: Record<string, string> = {
    violet: 'text-violet-300',
    cyan: 'text-cyan-300',
    emerald: 'text-emerald-300',
    amber: 'text-amber-300',
    rose: 'text-rose-300',
  };
  const topBar: Record<string, string> = {
    violet: 'from-violet-500/60 via-violet-500/10 to-transparent',
    cyan: 'from-cyan-400/60 via-cyan-400/10 to-transparent',
    emerald: 'from-emerald-400/60 via-emerald-400/10 to-transparent',
    amber: 'from-amber-400/60 via-amber-400/10 to-transparent',
    rose: 'from-rose-500/60 via-rose-500/10 to-transparent',
  };
  return (
    <div className={`glass-panel rounded-xl p-4 border transition-all relative overflow-hidden ${ring[accent]}`}>
      <div className={`absolute inset-x-0 top-0 h-px bg-gradient-to-r ${topBar[accent]}`} />
      <div className="flex items-center justify-between mb-2">
        <span className="text-[10px] font-mono font-medium uppercase tracking-[0.14em] text-slate-400">{label}</span>
        {icon && <span className="text-slate-400">{icon}</span>}
      </div>
      <div className={`text-2xl font-bold font-mono tracking-tight ${valCol[accent]}`}>{value}</div>
      {sub && <div className="text-[11px] text-slate-400 mt-1 leading-snug">{sub}</div>}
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
    <div className="flex flex-col md:flex-row md:items-end justify-between gap-3 pb-4 border-b border-slate-800/70">
      <div>
        {eyebrow && (
          <div className="inline-flex items-center gap-2 text-[10px] font-mono uppercase tracking-[0.22em] text-cyan-400 mb-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-cyan-400" />
            {eyebrow}
          </div>
        )}
        <h1 className="text-2xl lg:text-[28px] font-bold text-white tracking-tight leading-tight">{title}</h1>
        {subtitle && <p className="text-sm text-slate-400 mt-1 max-w-3xl leading-relaxed">{subtitle}</p>}
      </div>
      {action}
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
    <div className="glass-panel rounded-2xl p-10 text-center max-w-xl mx-auto mt-10">
      <div className="w-14 h-14 mx-auto rounded-2xl bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center mb-4">
        <ScanSearch className="w-7 h-7 text-cyan-300" />
      </div>
      <h2 className="text-lg font-semibold text-white mb-2">No Active Investigation Loaded</h2>
      <p className="text-sm text-slate-400 mb-6 leading-relaxed">
        Scan an image or load a saved case from history to inspect <span className="text-cyan-300 font-medium">{moduleName}</span> with real backend forensic outputs.
      </p>
      <div className="flex flex-wrap items-center justify-center gap-3">
        <button
          onClick={() => onNavigate('scanner')}
          className="px-4 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-violet-600 text-white text-sm font-semibold hover:brightness-110 transition inline-flex items-center gap-1.5"
        >
          <CheckCircle2 className="w-4 h-4" /> Open Image Scanner
        </button>
        <button
          onClick={() => onNavigate('history')}
          className="px-4 py-2.5 rounded-lg bg-slate-900/90 border border-slate-700/80 text-slate-200 text-sm hover:border-cyan-500/40 transition"
        >
          Browse History
        </button>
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
      ? 'bg-rose-500/12 border-rose-500/35 text-rose-200'
      : tone === 'warn'
        ? 'bg-amber-500/12 border-amber-500/35 text-amber-200'
        : 'bg-cyan-500/12 border-cyan-500/35 text-cyan-100';
  return (
    <div className={`rounded-xl border px-4 py-3 text-xs flex items-start gap-2.5 ${cls}`}>
      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
      <div className="leading-relaxed">{children}</div>
    </div>
  );
}
