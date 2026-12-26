import React from 'react';
import { AlertTriangle, Eye, ShieldAlert } from 'lucide-react';

export interface ForensicStructure {
  overall_assessment: string;
  authenticity_status?: string;
  model_prediction?: string;
  measured_score_label?: string;
  measured_score_value?: number | null;
  domain_status?: string;
  evidence_observed?: string[];
  scope_and_limitations?: string[];
  does_not_establish?: string[];
}

export function ForensicStructurePanel({
  structure,
  verdict,
}: {
  structure?: ForensicStructure | null;
  verdict?: string;
}) {
  if (!structure) return null;
  const v = (structure.overall_assessment || verdict || '').toUpperCase();
  const isInconclusive = v.includes('INCONCLUSIVE') || v.includes('UNKNOWN');
  const isFlagged = v.includes('SYNTHETIC') || v.includes('SPOOFED') || v.includes('DEEPFAKE');
  const scoreTxt =
    typeof structure.measured_score_value === 'number'
      ? `${(structure.measured_score_value * 100).toFixed(1)}%`
      : 'N/A';

  return (
    <div className="border border-[#2A2723] bg-[#14120F] divide-y divide-[#2A2723]">
      <div className="px-5 py-3 bg-[#191612] flex flex-wrap items-center justify-between gap-2">
        <span className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#C96A3A]">
          Structured Forensic Evidence Summary
        </span>
        <span
          className={`text-[10px] font-mono uppercase tracking-[0.14em] px-2 py-0.5 border ${
            isFlagged
              ? 'border-[#B84F4F]/50 bg-[#B84F4F]/12 text-[#E09393]'
              : 'border-[#C48F3F]/50 bg-[#C48F3F]/12 text-[#E0BC7A]'
          }`}
        >
          Authenticity: {structure.authenticity_status || 'NOT ESTABLISHED'}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-[#2A2723]">
        <div className="p-4 space-y-1">
          <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#7E776D]">
            1. Overall Assessment
          </div>
          <div
            className={`text-sm font-mono font-semibold ${
              isInconclusive ? 'text-[#E0BC7A]' : isFlagged ? 'text-[#E09393]' : 'text-[#F2EFE9]'
            }`}
          >
            {structure.overall_assessment}
          </div>
          {structure.domain_status && (
            <div className="text-[10px] font-mono text-[#9E978C] pt-0.5">
              Domain: {structure.domain_status.replace(/_/g, ' ')}
            </div>
          )}
        </div>
        <div className="p-4 space-y-1">
          <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#7E776D]">
            2. Model Prediction
          </div>
          <div className="text-xs text-[#F2EFE9] leading-relaxed">
            {structure.model_prediction || 'Unavailable'}
          </div>
        </div>
        <div className="p-4 space-y-1">
          <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#7E776D]">
            3. Measured Score & Meaning
          </div>
          <div className="text-base font-mono font-semibold text-[#F2EFE9]">{scoreTxt}</div>
          <div className="text-[10.5px] text-[#9E978C] leading-snug">
            {structure.measured_score_label || 'Uncalibrated model output'}
          </div>
        </div>
      </div>

      {structure.evidence_observed && structure.evidence_observed.length > 0 && (
        <div className="p-4 space-y-2">
          <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#9E978C] flex items-center gap-1.5">
            <Eye className="w-3.5 h-3.5 text-[#C96A3A]" /> 4. Evidence Actually Observed
          </div>
          <ul className="space-y-1 text-[11.5px] text-[#D7D1C8]">
            {structure.evidence_observed.map((line, i) => (
              <li key={i} className="leading-relaxed">
                — {line}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-[#2A2723]">
        <div className="p-4 space-y-2">
          <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#E0BC7A] flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5" /> 5. Model Scope & Limitations
          </div>
          <ul className="space-y-1 text-[11px] text-[#B8B0A5]">
            {(structure.scope_and_limitations || []).map((line, i) => (
              <li key={i} className="leading-relaxed">
                • {line}
              </li>
            ))}
          </ul>
        </div>
        <div className="p-4 space-y-2 bg-[#171310]">
          <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#E09393] flex items-center gap-1.5">
            <ShieldAlert className="w-3.5 h-3.5" /> 6. What This Result Does NOT Establish
          </div>
          <ul className="space-y-1 text-[11px] text-[#D7C4BC]">
            {(structure.does_not_establish || []).map((line, i) => (
              <li key={i} className="leading-relaxed">
                • {line}
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
