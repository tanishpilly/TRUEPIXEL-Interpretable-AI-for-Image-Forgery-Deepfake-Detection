import React from 'react';
import { Info } from 'lucide-react';
import { EmptyInvestigationState, IndicatorPill, SectionHeader } from '../components/ShellComponents';
import type { Investigation, PageId } from '../types/forensics';

const TEST_LABELS: Record<string, string> = {
  noise: 'Noise Residual Analysis',
  compression_ela: 'Compression / Error Level Analysis',
  metadata: 'Metadata & Container Analysis',
  edge: 'Edge & Sharpness Analysis',
  copy_move: 'Copy-Move Duplication (ORB)',
  integrity: 'Image Integrity Fingerprint',
};

export function PixelDnaPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  if (!investigation) {
    return <EmptyInvestigationState moduleName="PixelDNA Analysis" onNavigate={onNavigate} />;
  }

  return (
    <div className="space-y-7">
      <SectionHeader
        eyebrow="Forensic Analysis · Signal Measurements"
        title="PixelDNA"
        subtitle="Six independent signal-level and container examinations. Anomaly scores are reported strictly as experimental indicators in [0, 1] — never calibrated forgery probabilities."
      />

      <div className="bg-[#161411] border-l-2 border-[#C96A3A] border-y border-r border-y-[#2A2723] border-r-[#2A2723] px-4 py-3 text-xs text-[#C8C0B5] flex items-start gap-2.5">
        <Info className="w-4 h-4 text-[#C96A3A] shrink-0 mt-0.5" />
        <span className="leading-relaxed">
          <strong className="text-[#F2EFE9]">Anti-Double-Counting Rule:</strong> Noise, Compression/ELA, and Edge analyses share high-frequency image dependencies. Inside Evidence Fusion they are collapsed into a single correlated residual family rather than counted as three separate votes.
        </span>
      </div>

      {/* Numbered laboratory ledger rows (01–06) */}
      <div className="border border-[#2A2723] divide-y divide-[#2A2723] bg-[#171512]">
        {investigation.forensics.map((test, idx) => {
          const barColor =
            test.indicator_level === 'elevated'
              ? '#B84F4F'
              : test.indicator_level === 'moderate'
                ? '#C48F3F'
                : '#6F9E7E';
          const num = String(idx + 1).padStart(2, '0');
          return (
            <article key={test.test_name} className="p-5 sm:p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Index & Summary Column */}
              <div className={`${test.overlay_url ? 'lg:col-span-7' : 'lg:col-span-12'} space-y-4`}>
                <div className="flex flex-wrap items-baseline justify-between gap-3 pb-3 border-b border-[#23201C]">
                  <div className="flex items-baseline gap-3">
                    <span className="font-mono text-2xl font-light text-[#C96A3A] leading-none">{num}</span>
                    <div>
                      <h2 className="text-base font-semibold text-[#F2EFE9]">
                        {TEST_LABELS[test.test_name] || test.test_name}
                      </h2>
                      <div className="text-[10px] font-mono text-[#70695F] mt-0.5 uppercase tracking-[0.12em]">
                        map_type: {test.map_type || 'none'}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-3">
                    {test.signal_score !== null && (
                      <span className="font-mono text-lg font-semibold text-[#F2EFE9]">
                        {(test.signal_score * 100).toFixed(0)}
                        <span className="text-[11px] text-[#70695F] font-normal">/100</span>
                      </span>
                    )}
                    <IndicatorPill level={test.indicator_level} />
                  </div>
                </div>

                {test.signal_score !== null && (
                  <div className="h-1.5 bg-[#23201C] overflow-hidden">
                    <div
                      className="h-full transition-all duration-500"
                      style={{
                        width: `${Math.max(3, test.signal_score * 100)}%`,
                        backgroundColor: barColor,
                      }}
                    />
                  </div>
                )}

                <p className="text-[13px] text-[#C8C0B5] leading-relaxed">{test.summary}</p>

                {/* Technical key-value ledger */}
                {Object.keys(test.metrics || {}).length > 0 && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-px bg-[#2A2723] border border-[#2A2723] text-[11px] font-mono">
                    {Object.entries(test.metrics || {})
                      .slice(0, 8)
                      .map(([k, v]) => (
                        <div key={k} className="bg-[#13110F] px-3 py-2 flex justify-between gap-3 overflow-hidden">
                          <span className="text-[#7E776D] truncate">{k}</span>
                          <span className="text-[#F2EFE9] truncate">
                            {typeof v === 'object' ? JSON.stringify(v) : String(v)}
                          </span>
                        </div>
                      ))}
                  </div>
                )}

                {test.limitations?.length > 0 && (
                  <div className="pt-2 space-y-1">
                    <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#E0BC7A]">
                      Methodological Limitations
                    </div>
                    <ul className="space-y-0.5 text-[11.5px] text-[#8E877D]">
                      {test.limitations.map((l, i) => (
                        <li key={i} className="flex items-start gap-2">
                          <span className="text-[#C48F3F] shrink-0">—</span>
                          <span>{l}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>

              {/* Overlay Evidence Plate */}
              {test.overlay_url && (
                <div className="lg:col-span-5 bg-[#0E0D0B] border border-[#2A2723] p-3 flex flex-col gap-2">
                  <div className="flex items-center justify-between text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D]">
                    <span>Plate {num} · Visual Map</span>
                    <span>{test.test_name}</span>
                  </div>
                  <div className="bg-[#0A0908] flex items-center justify-center p-2">
                    <img
                      src={test.overlay_url}
                      alt={test.test_name}
                      className="max-h-60 w-full object-contain"
                    />
                  </div>
                </div>
              )}
            </article>
          );
        })}
      </div>
    </div>
  );
}
