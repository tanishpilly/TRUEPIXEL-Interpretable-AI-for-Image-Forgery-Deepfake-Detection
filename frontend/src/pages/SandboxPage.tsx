import React, { useState } from 'react';
import { Download, FlaskConical, Loader2, Play } from 'lucide-react';
import { InlineAlert, SectionHeader, VerdictBadge } from '../components/ShellComponents';
import { api } from '../services/api';
import type { DemoSample, Investigation, PageId } from '../types/forensics';

export function SandboxPage({
  activeInvestigation,
  samples,
  onInvestigated,
  onNavigate,
}: {
  activeInvestigation: Investigation | null;
  samples: DemoSample[];
  onInvestigated: (inv: Investigation) => void;
  onNavigate: (p: PageId) => void;
}) {
  const [operation, setOperation] = useState<'copy_move' | 'paste_object' | 'remove_region' | 'compress'>('copy_move');
  const [selectedSample, setSelectedSample] = useState<string>(samples[0]?.id || 'au_1');
  const [useActive, setUseActive] = useState<boolean>(!!activeInvestigation);
  const [quality, setQuality] = useState(35);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setError(null);
    setRunning(true);
    try {
      const res = await api.sandboxManipulate({
        investigation_id: useActive && activeInvestigation ? activeInvestigation.id : undefined,
        sample_id: !useActive || !activeInvestigation ? selectedSample : undefined,
        operation,
        region: { x: 0.14, y: 0.18, w: 0.24, h: 0.24 },
        target_x: 0.56,
        target_y: 0.44,
        quality,
        auto_analyze: true,
      });
      setResult(res);
      if (res.investigation) onInvestigated(res.investigation);
    } catch (e: any) {
      setError(e.message || 'Sandbox failed.');
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Experimental Bench · Controlled Synthesis"
        title="Manipulation Sandbox"
        subtitle="Synthesize reproducible image edits (copy-move clone, patch splice, Telea object removal, JPEG recompression) and immediately pass the output through TRUEPIXEL."
      />

      <InlineAlert tone="warn">
        <strong>Provenance Isolation:</strong> All sandbox outputs are tagged <code className="font-mono">sandbox_generated</code> and stored separately from independently sourced evaluation samples.
      </InlineAlert>

      {/* Slim Horizontal Bench Control Bar */}
      <div className="lab-panel p-5 grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
        <div className="md:col-span-4 space-y-1.5">
          <label className="block text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#9E978C]">
            Source Specimen
          </label>
          {activeInvestigation && (
            <label className="flex items-center gap-2 text-xs text-[#C8C0B5] pb-1">
              <input
                type="checkbox"
                checked={useActive}
                onChange={(e) => setUseActive(e.target.checked)}
                className="accent-[#C96A3A]"
              />
              <span className="truncate">Active: {activeInvestigation.filename}</span>
            </label>
          )}
          {(!useActive || !activeInvestigation) && (
            <select
              value={selectedSample}
              onChange={(e) => setSelectedSample(e.target.value)}
              className="w-full bg-[#13110F] border border-[#3C3731] px-3 py-2 text-xs text-[#F2EFE9] focus:outline-none focus:border-[#C96A3A]"
            >
              {samples.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.filename} ({s.true_label})
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="md:col-span-5 space-y-1.5">
          <label className="block text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#9E978C]">
            Manipulation Operation
          </label>
          <select
            value={operation}
            onChange={(e) => setOperation(e.target.value as any)}
            className="w-full bg-[#13110F] border border-[#3C3731] px-3 py-2 text-xs text-[#F2EFE9] focus:outline-none focus:border-[#C96A3A]"
          >
            <option value="copy_move">Copy-Move Region Duplication</option>
            <option value="paste_object">Splice / Paste Color-Shifted Patch</option>
            <option value="remove_region">Object Removal (Telea Inpainting)</option>
            <option value="compress">Heavy JPEG Recompression</option>
          </select>
          {operation === 'compress' && (
            <div className="pt-1.5 flex items-center gap-3 text-[11px] font-mono text-[#D7D1C8]">
              <span>Q={quality}</span>
              <input
                type="range"
                min={10}
                max={90}
                value={quality}
                onChange={(e) => setQuality(+e.target.value)}
                className="flex-1 lab-range"
              />
            </div>
          )}
        </div>

        <div className="md:col-span-3">
          <button
            onClick={handleRun}
            disabled={running || (!useActive && samples.length === 0)}
            className="w-full py-2.5 px-4 bg-[#C96A3A] hover:bg-[#D87A4A] text-[11px] font-mono font-semibold uppercase tracking-[0.12em] text-[#11100E] disabled:opacity-50 inline-flex items-center justify-center gap-1.5 transition"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {running ? 'Synthesizing…' : 'Apply & Scan'}
          </button>
        </div>
      </div>

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      {result && (
        <div className="border border-[#2A2723] bg-[#171512]">
          <div className="px-5 py-4 border-b border-[#2A2723] bg-[#13110F] flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-[9.5px] font-mono px-2 py-0.5 border border-[#C48F3F]/45 bg-[#C48F3F]/12 text-[#E0BC7A] tracking-[0.1em]">
                SANDBOX_GENERATED
              </span>
              <span className="text-sm font-medium text-[#F2EFE9]">{result.manipulation_details?.description}</span>
            </div>
            {result.investigation && <VerdictBadge verdict={result.investigation.final_verdict} large />}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 divide-y md:divide-y-0 md:divide-x divide-[#2A2723]">
            <div className="md:col-span-6 bg-[#0A0908] p-5 text-center space-y-3">
              <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">
                Synthesized Output
              </div>
              <img src={result.manipulated_url} alt="Manipulated" className="max-h-80 mx-auto border border-[#2A2723]" />
              <a
                href={result.manipulated_url}
                download={result.manipulated_filename}
                className="inline-flex items-center gap-1.5 text-[11px] font-mono text-[#C96A3A] hover:underline"
              >
                <Download className="w-3.5 h-3.5" /> Export Image File
              </a>
            </div>

            {result.investigation && (
              <div className="md:col-span-6 p-5 flex flex-col justify-between gap-5">
                <div className="space-y-4">
                  <div>
                    <div className="text-[9.5px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">
                      Detection Outcome
                    </div>
                    <p className="text-[13px] text-[#D7D1C8] mt-1.5 leading-relaxed">
                      {result.investigation.verdict_summary}
                    </p>
                  </div>

                  <div className="grid grid-cols-2 gap-px bg-[#2A2723] border border-[#2A2723] font-mono text-xs">
                    {result.investigation.forensics
                      .filter((f: any) => f.signal_score !== null)
                      .map((f: any) => (
                        <div key={f.test_name} className="bg-[#13110F] px-3 py-2.5 flex justify-between items-center">
                          <span className="text-[#8E877D] text-[10.5px]">{f.test_name}</span>
                          <span className="text-[#F2EFE9] font-semibold">
                            {(f.signal_score * 100).toFixed(0)}
                          </span>
                        </div>
                      ))}
                  </div>
                </div>

                <div className="flex flex-wrap gap-2 pt-3 border-t border-[#2A2723]">
                  <button
                    onClick={() => onNavigate('xray')}
                    className="px-3.5 py-2 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A] text-xs text-[#F2EFE9] transition"
                  >
                    Open in Forensic X-Ray
                  </button>
                  <button
                    onClick={() => onNavigate('pixeldna')}
                    className="px-3.5 py-2 bg-[#13110F] border border-[#2A2723] hover:border-[#3C3731] text-xs text-[#C8C0B5] hover:text-[#F2EFE9] transition"
                  >
                    Inspect PixelDNA Overlays
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {!result && !running && (
        <div className="lab-panel p-10 text-center space-y-2 text-xs text-[#8E877D]">
          <FlaskConical className="w-6 h-6 text-[#70695F] mx-auto" />
          <p>Select a source specimen and operation above, then click Apply &amp; Scan to generate a live test case.</p>
        </div>
      )}
    </div>
  );
}
