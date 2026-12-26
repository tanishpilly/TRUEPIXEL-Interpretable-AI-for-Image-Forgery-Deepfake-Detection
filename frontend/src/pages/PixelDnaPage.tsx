import React from 'react';
import { Info } from 'lucide-react';
import { EmptyInvestigationState, IndicatorPill, SectionHeader } from '../components/ShellComponents';
import type { Investigation, PageId } from '../types/forensics';

const TEST_LABELS: Record<string, string> = {
  noise: 'A. Noise Residual Analysis',
  compression_ela: 'B. Compression / Error Level Analysis',
  metadata: 'C. Metadata & Container Analysis',
  edge: 'D. Edge & Sharpness Analysis',
  copy_move: 'E. Copy-Move Duplication (ORB)',
  integrity: 'F. Image Integrity Fingerprint',
};

export function PixelDnaPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  if (!investigation) return <EmptyInvestigationState moduleName="PixelDNA Analysis" onNavigate={onNavigate} />;

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="MULTI-SOURCE FORENSIC ENGINE"
        title="PixelDNA Analysis"
        subtitle="Six independent, traceable signal-level and container examinations. Experimental anomaly scores are reported strictly as indicators in [0, 1] — never calibrated forgery probabilities."
      />

      <div className="rounded-xl bg-cyan-500/10 border border-cyan-500/25 px-4 py-3 text-xs text-cyan-100 flex items-start gap-2.5">
        <Info className="w-4 h-4 text-cyan-300 shrink-0 mt-0.5" />
        <span>
          <strong>Anti-Double-Counting Notice:</strong> Noise, Compression/ELA, and Edge analyses share high-frequency image dependencies. In Evidence Fusion they are collapsed into a single correlated residual family rather than counted as three independent votes.
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {investigation.forensics.map((test) => (
          <div key={test.test_name} className="glass-panel rounded-2xl overflow-hidden flex flex-col">
            <div className="p-4 border-b border-slate-800/80 flex items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-white">{TEST_LABELS[test.test_name] || test.test_name}</h2>
                <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                  map_type: {test.map_type || 'none'}
                </div>
              </div>
              <div className="flex items-center gap-2">
                {test.signal_score !== null && (
                  <span className="font-mono text-sm font-bold text-white">{(test.signal_score * 100).toFixed(0)}/100</span>
                )}
                <IndicatorPill level={test.indicator_level} />
              </div>
            </div>

            {test.overlay_url && (
              <div className="bg-black/60 border-b border-slate-800/60 p-3 flex justify-center">
                <img
                  src={test.overlay_url}
                  alt={test.test_name}
                  className="max-h-60 rounded-lg object-contain border border-slate-700/60"
                />
              </div>
            )}

            <div className="p-4 space-y-3 flex-1 flex flex-col">
              <p className="text-xs text-slate-200 leading-relaxed">{test.summary}</p>

              {test.signal_score !== null && (
                <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      test.indicator_level === 'elevated'
                        ? 'bg-rose-500'
                        : test.indicator_level === 'moderate'
                          ? 'bg-amber-400'
                          : 'bg-emerald-400'
                    }`}
                    style={{ width: `${Math.max(4, test.signal_score * 100)}%` }}
                  />
                </div>
              )}

              <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono">
                {Object.entries(test.metrics || {}).slice(0, 8).map(([k, v]) => (
                  <div key={k} className="bg-slate-900/70 rounded px-2 py-1 border border-slate-800/80 flex justify-between gap-2 overflow-hidden">
                    <span className="text-slate-400 truncate">{k}</span>
                    <span className="text-cyan-200 truncate">
                      {typeof v === 'object' ? JSON.stringify(v) : String(v)}
                    </span>
                  </div>
                ))}
              </div>

              {test.limitations?.length > 0 && (
                <div className="mt-auto pt-2 border-t border-slate-800/60">
                  <div className="text-[10px] font-mono uppercase tracking-wider text-amber-300/90 mb-1">Limitations</div>
                  <ul className="space-y-0.5 text-[11px] text-slate-400 list-disc list-inside">
                    {test.limitations.map((l, i) => (
                      <li key={i}>{l}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
