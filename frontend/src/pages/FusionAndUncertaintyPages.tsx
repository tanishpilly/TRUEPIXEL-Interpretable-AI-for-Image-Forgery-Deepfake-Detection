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
  if (!investigation) {
    return <EmptyInvestigationState moduleName="Evidence Fusion" onNavigate={onNavigate} />;
  }
  const f = investigation.fusion || {};

  return (
    <div className="space-y-7">
      <SectionHeader
        eyebrow="Intelligence · Structured Ruling Brief"
        title="Evidence Fusion"
        subtitle="Keeps independent detectors unmerged, groups correlated signal-residual tests to prevent double-counting, and explicitly separates supporting from contradictory evidence."
      />

      {/* Formal Ruling Masthead */}
      <div className="lab-panel border-t-2 border-t-[#C96A3A] p-6 flex flex-col lg:flex-row lg:items-start justify-between gap-6">
        <div className="space-y-3 max-w-3xl">
          <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#C96A3A]">
            Final AI-Origin Assessment
          </div>
          <p className="text-[14px] text-[#F2EFE9] leading-relaxed">
            {f.reasoning || investigation.verdict_summary}
          </p>
          {f.probability_policy && (
            <p className="text-xs text-[#8E877D] leading-relaxed border-t border-[#23201C] pt-2.5">
              {f.probability_policy}
            </p>
          )}
          {f.manipulation_finding?.status && (
            <div className="inline-flex flex-wrap items-center gap-2.5 bg-[#13110F] border border-[#2A2723] px-3.5 py-2 text-[11px] font-mono">
              <span className="text-[#9E978C] uppercase">Separate CASIA V2 Edit Check:</span>
              <span className="text-[#F2EFE9] font-semibold uppercase">{f.manipulation_finding.status}</span>
              {f.manipulation_finding.score !== null && f.manipulation_finding.score !== undefined && (
                <span className="text-[#C96A3A]">
                  ({(f.manipulation_finding.score * 100).toFixed(1)}% tampered)
                </span>
              )}
            </div>
          )}
        </div>
        <div className="shrink-0">
          <VerdictBadge verdict={investigation.final_verdict} large />
        </div>
      </div>

      {/* Evidence Family Ledger Table */}
      <div className="lab-panel overflow-x-auto">
        <div className="px-5 py-3 bg-[#13110F] border-b border-[#2A2723] text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">
          Evidence Family Ledger
        </div>
        <table className="w-full text-xs">
          <thead>
            <tr className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D] border-b border-[#2A2723]">
              <th className="text-left py-2.5 px-5 font-medium">Evidence Family</th>
              <th className="text-left py-2.5 px-3 font-medium">Weight Role</th>
              <th className="text-left py-2.5 px-3 font-medium">Stance</th>
              <th className="text-left py-2.5 px-3 font-medium">Raw Score</th>
              <th className="text-left py-2.5 px-5 font-medium">Assessment Note</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#23201C]">
            {(f.evidence_families || []).map((fam: any, idx: number) => (
              <tr key={idx} className="hover:bg-[#1B1815]">
                <td className="py-3 px-5 font-medium text-[#F2EFE9]">{fam.family}</td>
                <td className="py-3 px-3 font-mono text-[10.5px] text-[#C96A3A]">{fam.weight_role}</td>
                <td className="py-3 px-3 font-mono text-[10.5px] uppercase text-[#D7D1C8]">{fam.stance}</td>
                <td className="py-3 px-3 font-mono text-[#F2EFE9] font-semibold">
                  {fam.raw_score !== null && fam.raw_score !== undefined ? fam.raw_score.toFixed(3) : 'Info'}
                </td>
                <td className="py-3 px-5 text-[#9E978C] leading-snug max-w-md">{fam.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Supporting vs Contradictory Two-Column Ruling */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-px bg-[#2A2723] border border-[#2A2723]">
        <div className="bg-[#171512] p-5 space-y-3">
          <h3 className="text-[11px] font-mono uppercase tracking-[0.18em] text-[#9CC7A8] flex items-center gap-2 pb-2 border-b border-[#23201C]">
            <CheckCircle2 className="w-3.5 h-3.5" /> Supporting Evidence
          </h3>
          {(f.supporting_evidence || []).length === 0 ? (
            <div className="text-xs text-[#8E877D]">None logged for this assessment.</div>
          ) : (
            <div className="divide-y divide-[#23201C]">
              {(f.supporting_evidence || []).map((s: any, i: number) => (
                <div key={i} className="py-3 text-xs space-y-1">
                  <div className="font-semibold text-[#F2EFE9]">{s.source}</div>
                  <div className="text-[#A39B90] leading-relaxed">{s.detail}</div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="bg-[#171512] p-5 space-y-3">
          <h3 className="text-[11px] font-mono uppercase tracking-[0.18em] text-[#E09393] flex items-center gap-2 pb-2 border-b border-[#23201C]">
            <XCircle className="w-3.5 h-3.5" /> Contradictory Evidence
          </h3>
          {(f.contradictory_evidence || []).length === 0 ? (
            <div className="text-xs text-[#8E877D]">No direct contradictions detected.</div>
          ) : (
            <div className="divide-y divide-[#23201C]">
              {(f.contradictory_evidence || []).map((c: any, i: number) => (
                <div key={i} className="py-3 text-xs space-y-1">
                  <div className="font-semibold text-[#F2EFE9]">{c.source}</div>
                  <div className="text-[#A39B90] leading-relaxed">{c.detail}</div>
                </div>
              ))}
            </div>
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
  if (!investigation) {
    return <EmptyInvestigationState moduleName="Uncertainty Shield" onNavigate={onNavigate} />;
  }
  const u = investigation.uncertainty || {};
  const level = (u.level || 'unknown').toLowerCase();
  const levelCol =
    level === 'high' ? 'text-[#E09393]' : level === 'moderate' ? 'text-[#E0BC7A]' : 'text-[#9CC7A8]';
  const meterIdx = level === 'high' ? 2 : level === 'moderate' ? 1 : 0;

  return (
    <div className="space-y-7">
      <SectionHeader
        eyebrow="Intelligence · Calibrated Caution & Abstention"
        title="Uncertainty Shield"
        subtitle="Surfaces domain shifts, borderline scores, model disagreement, missing detectors, and compression caveats so TRUEPIXEL can abstain rather than overclaim."
      />

      {/* Visual Uncertainty Band Meter */}
      <div className="lab-panel p-6 space-y-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-4">
            <div className="w-11 h-11 bg-[#1E1B18] border border-[#3C3731] flex items-center justify-center shrink-0">
              <ShieldAlert className={`w-5 h-5 ${levelCol}`} />
            </div>
            <div>
              <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                Overall Uncertainty Band
              </div>
              <div className={`font-editorial text-4xl capitalize leading-tight mt-0.5 ${levelCol}`}>
                {level}
              </div>
            </div>
          </div>
          <div className="lg:text-right space-y-2 max-w-md">
            <p className="text-xs text-[#C8C0B5] leading-relaxed">{u.recommendation}</p>
            <div>
              <VerdictBadge verdict={investigation.final_verdict} />
            </div>
          </div>
        </div>

        {/* 3-tier architectural band indicator */}
        <div className="grid grid-cols-3 gap-2 pt-2">
          {[
            { label: 'Low', active: meterIdx === 0, color: '#6F9E7E' },
            { label: 'Moderate', active: meterIdx === 1, color: '#C48F3F' },
            { label: 'High', active: meterIdx === 2, color: '#B84F4F' },
          ].map((band) => (
            <div key={band.label} className="space-y-1.5">
              <div
                className="h-2 transition-opacity"
                style={{
                  backgroundColor: band.active ? band.color : '#23201C',
                }}
              />
              <div
                className={`text-[10px] font-mono uppercase tracking-[0.14em] ${
                  band.active ? 'text-[#F2EFE9]' : 'text-[#70695F]'
                }`}
              >
                {band.label}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Severity-Ordered Caution Log */}
      <div className="border border-[#2A2723] divide-y divide-[#2A2723] bg-[#171512]">
        <div className="px-5 py-3 bg-[#13110F] flex items-center justify-between text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">
          <span>Active Caution Flags</span>
          <span>{(u.flags || []).length} logged</span>
        </div>
        {(u.flags || []).length === 0 ? (
          <div className="p-8 text-xs text-[#8E877D]">No uncertainty flags raised for this specimen.</div>
        ) : (
          (u.flags || []).map((flag, i) => {
            const bar =
              flag.severity === 'high'
                ? '#B84F4F'
                : flag.severity === 'medium'
                  ? '#C48F3F'
                  : '#70695F';
            const badge =
              flag.severity === 'high'
                ? 'text-[#E09393] border-[#B84F4F]/45 bg-[#B84A4A]/12'
                : flag.severity === 'medium'
                  ? 'text-[#E0BC7A] border-[#C48F3F]/40 bg-[#C48F3F]/10'
                  : 'text-[#A39B90] border-[#3C3731] bg-[#1E1B18]';
            return (
              <div key={i} className="p-5 flex items-start gap-4" style={{ borderLeft: `3px solid ${bar}` }}>
                <AlertTriangle
                  className="w-4 h-4 shrink-0 mt-0.5"
                  style={{ color: bar }}
                />
                <div className="space-y-1 flex-1 min-w-0">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="text-[13.5px] font-semibold text-[#F2EFE9]">{flag.title}</span>
                    <span className={`font-mono text-[9.5px] uppercase tracking-[0.1em] px-1.5 py-0.5 border ${badge}`}>
                      {flag.severity}
                    </span>
                  </div>
                  <p className="text-xs text-[#A39B90] leading-relaxed">{flag.detail}</p>
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
