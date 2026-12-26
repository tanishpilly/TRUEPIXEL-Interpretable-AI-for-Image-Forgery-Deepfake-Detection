import React from 'react';
import { AlertTriangle, CheckCircle2, ShieldAlert, XCircle } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader, VerdictBadge } from '../components/ShellComponents';
import type { Investigation, PageId } from '../types/forensics';

export function EvidenceFusionPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  if (!investigation) return <EmptyInvestigationState moduleName="Evidence Fusion" onNavigate={onNavigate} />;
  const f = investigation.fusion || {};

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="MULTI-FAMILY SYNTHESIS"
        title="Evidence Fusion Engine"
        subtitle="Preserves independent detectors unmerged, groups correlated signal-residual tests to prevent double-counting, and surfaces supporting vs contradictory evidence transparently."
      />

      <div className="glass-panel-glow rounded-2xl p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1.5 max-w-3xl">
          <div className="text-[11px] font-mono text-cyan-400">FINAL AI-ORIGIN CLASSIFICATION</div>
          <p className="text-sm text-slate-200 leading-relaxed">{f.reasoning || investigation.verdict_summary}</p>
          <p className="text-[11px] text-slate-400 pt-1">{f.probability_policy}</p>
          {f.manipulation_finding?.status && (
            <div className="mt-2 inline-flex flex-wrap items-center gap-2 rounded-lg bg-slate-900/80 border border-slate-700/80 px-3 py-1.5 text-[11px] text-slate-200">
              <span className="font-mono uppercase text-cyan-300">Separate Manipulation Check (CASIA V2):</span>
              <span className="font-semibold uppercase">{f.manipulation_finding.status}</span>
              {f.manipulation_finding.score !== null && f.manipulation_finding.score !== undefined && (
                <span className="font-mono text-slate-400">({(f.manipulation_finding.score * 100).toFixed(1)}% tampered)</span>
              )}
            </div>
          )}
        </div>
        <VerdictBadge verdict={investigation.final_verdict} large />
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {(f.evidence_families || []).map((fam: any, idx: number) => (
          <div key={idx} className="glass-panel rounded-xl p-4 space-y-2">
            <div className="text-[10px] font-mono uppercase tracking-wider text-violet-300">{fam.weight_role}</div>
            <div className="text-sm font-semibold text-white">{fam.family}</div>
            <div className="flex items-center justify-between font-mono text-xs">
              <span className="text-slate-400">Stance: <strong className="text-cyan-300">{fam.stance}</strong></span>
              <span className="text-white font-bold">{fam.raw_score !== null && fam.raw_score !== undefined ? fam.raw_score.toFixed(3) : 'Info'}</span>
            </div>
            <p className="text-[11px] text-slate-400 leading-relaxed">{fam.note}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="glass-panel rounded-2xl p-5 space-y-3">
          <h3 className="text-sm font-semibold text-emerald-300 flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4" /> Supporting Evidence
          </h3>
          {(f.supporting_evidence || []).length === 0 ? (
            <div className="text-xs text-slate-400">None logged for this assessment.</div>
          ) : (
            (f.supporting_evidence || []).map((s: any, i: number) => (
              <div key={i} className="rounded-lg bg-emerald-500/10 border border-emerald-500/25 p-3 text-xs">
                <div className="font-semibold text-emerald-200">{s.source}</div>
                <div className="text-slate-300 mt-0.5">{s.detail}</div>
              </div>
            ))
          )}
        </div>

        <div className="glass-panel rounded-2xl p-5 space-y-3">
          <h3 className="text-sm font-semibold text-rose-300 flex items-center gap-2">
            <XCircle className="w-4 h-4" /> Contradictory Evidence
          </h3>
          {(f.contradictory_evidence || []).length === 0 ? (
            <div className="text-xs text-slate-400">No direct contradictions detected.</div>
          ) : (
            (f.contradictory_evidence || []).map((c: any, i: number) => (
              <div key={i} className="rounded-lg bg-rose-500/10 border border-rose-500/25 p-3 text-xs">
                <div className="font-semibold text-rose-200">{c.source}</div>
                <div className="text-slate-300 mt-0.5">{c.detail}</div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

export function UncertaintyShieldPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  if (!investigation) return <EmptyInvestigationState moduleName="Uncertainty Shield" onNavigate={onNavigate} />;
  const u = investigation.uncertainty || {};
  const levelCol = u.level === 'high' ? 'text-rose-300' : u.level === 'moderate' ? 'text-amber-300' : 'text-emerald-300';

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="CALIBRATED CAUTION & ABSTENTION"
        title="Uncertainty Shield"
        subtitle="Explicitly detects model disagreement, borderline scores, cross-examination instability, missing detectors, and format caveats — allowing TRUEPIXEL to return INCONCLUSIVE rather than forcing a guess."
      />

      <div className="glass-panel-glow rounded-2xl p-6 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-amber-500/15 border border-amber-500/35 flex items-center justify-center">
            <ShieldAlert className="w-6 h-6 text-amber-300" />
          </div>
          <div>
            <div className="text-[11px] font-mono text-slate-400 uppercase">Uncertainty Level</div>
            <div className={`text-2xl font-bold font-mono uppercase ${levelCol}`}>{u.level || 'unknown'}</div>
          </div>
        </div>
        <div className="text-right">
          <div className="text-xs text-slate-300 max-w-md">{u.recommendation}</div>
          <div className="mt-2"><VerdictBadge verdict={investigation.final_verdict} /></div>
        </div>
      </div>

      <div className="space-y-3">
        {(u.flags || []).map((flag, i) => {
          const sevStyle =
            flag.severity === 'high'
              ? 'border-rose-500/40 bg-rose-500/10'
              : flag.severity === 'medium'
                ? 'border-amber-500/35 bg-amber-500/10'
                : 'border-slate-700 bg-slate-900/70';
          return (
            <div key={i} className={`rounded-xl border p-4 flex items-start gap-3 ${sevStyle}`}>
              <AlertTriangle className={`w-4 h-4 shrink-0 mt-0.5 ${flag.severity === 'high' ? 'text-rose-300' : flag.severity === 'medium' ? 'text-amber-300' : 'text-cyan-300'}`} />
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm font-semibold text-white">{flag.title}</span>
                  <span className="font-mono text-[10px] uppercase px-2 py-0.5 rounded bg-black/40 text-slate-300">{flag.severity}</span>
                </div>
                <p className="text-xs text-slate-300 mt-1">{flag.detail}</p>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
