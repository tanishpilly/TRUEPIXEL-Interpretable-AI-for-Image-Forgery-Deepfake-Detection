import React, { useState } from 'react';
import { Download, FlaskConical, Loader2, Play } from 'lucide-react';
import { SectionHeader, VerdictBadge } from '../components/ShellComponents';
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
        eyebrow="LIVE EDUCATIONAL DEMONSTRATION"
        title="Manipulation Sandbox"
        subtitle="Create controlled manipulations (copy-move duplication, splice/paste, Telea object removal, JPEG recompression) and immediately run the full TRUEPIXEL pipeline. All outputs are strictly tagged as sandbox_generated."
      />

      <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 px-4 py-3 text-xs text-amber-200 flex items-center gap-2">
        <FlaskConical className="w-4 h-4 shrink-0" />
        Sandbox-generated images are strictly separated from independently sourced CASIA 2.0 evaluation data.
      </div>

      <div className="glass-panel rounded-2xl p-5 grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
        <div>
          <label className="block text-[11px] font-mono text-slate-400 uppercase mb-1.5">Source Image</label>
          {activeInvestigation && (
            <label className="flex items-center gap-2 text-xs text-slate-300 mb-2">
              <input type="checkbox" checked={useActive} onChange={(e) => setUseActive(e.target.checked)} className="accent-cyan-400" />
              Use active: {activeInvestigation.filename}
            </label>
          )}
          {(!useActive || !activeInvestigation) && (
            <select
              value={selectedSample}
              onChange={(e) => setSelectedSample(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-200"
            >
              {samples.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.filename} ({s.true_label})
                </option>
              ))}
            </select>
          )}
        </div>

        <div>
          <label className="block text-[11px] font-mono text-slate-400 uppercase mb-1.5">Manipulation Operation</label>
          <select
            value={operation}
            onChange={(e) => setOperation(e.target.value as any)}
            className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-200"
          >
            <option value="copy_move">Copy-Move Region Duplication</option>
            <option value="paste_object">Splice / Paste Color-Shifted Patch</option>
            <option value="remove_region">Object Removal (Telea Inpainting)</option>
            <option value="compress">Heavy JPEG Recompression</option>
          </select>
          {operation === 'compress' && (
            <div className="mt-2 flex items-center gap-2 text-xs text-slate-300">
              <span>Q={quality}</span>
              <input type="range" min={10} max={90} value={quality} onChange={(e) => setQuality(+e.target.value)} className="flex-1 accent-cyan-400" />
            </div>
          )}
        </div>

        <button
          onClick={handleRun}
          disabled={running || (!useActive && samples.length === 0)}
          className="px-4 py-2.5 rounded-lg bg-gradient-to-r from-violet-600 to-cyan-500 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50 inline-flex items-center justify-center gap-1.5"
        >
          {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
          {running ? 'Applying & Analyzing…' : 'Apply & Scan with TRUEPIXEL'}
        </button>
      </div>

      {error && <div className="rounded-xl bg-rose-500/15 border border-rose-500/35 px-4 py-3 text-sm text-rose-200">{error}</div>}

      {result && (
        <div className="glass-panel-glow rounded-2xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/35 mr-2">
                SANDBOX_GENERATED
              </span>
              <span className="text-sm font-semibold text-white">{result.manipulation_details?.description}</span>
            </div>
            {result.investigation && <VerdictBadge verdict={result.investigation.final_verdict} large />}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="bg-black/70 rounded-xl border border-slate-800 p-3 text-center">
              <div className="text-[11px] font-mono text-cyan-300 mb-2">MANIPULATED OUTPUT</div>
              <img src={result.manipulated_url} alt="Manipulated" className="max-h-72 mx-auto rounded-lg" />
              <a
                href={result.manipulated_url}
                download={result.manipulated_filename}
                className="inline-flex items-center gap-1 text-xs text-cyan-400 hover:underline mt-2"
              >
                <Download className="w-3.5 h-3.5" /> Export Manipulated Image
              </a>
            </div>

            {result.investigation && (
              <div className="space-y-3 text-xs">
                <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4 space-y-2">
                  <div className="font-semibold text-white">Detection Outcome</div>
                  <p className="text-slate-300">{result.investigation.verdict_summary}</p>
                  <div className="grid grid-cols-2 gap-2 pt-1 font-mono">
                    {result.investigation.forensics.filter((f: any) => f.signal_score !== null).map((f: any) => (
                      <div key={f.test_name} className="bg-slate-950/80 rounded px-2.5 py-1.5 border border-slate-800 flex justify-between">
                        <span className="text-slate-400">{f.test_name}</span>
                        <span className="text-cyan-300">{(f.signal_score * 100).toFixed(0)}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button onClick={() => onNavigate('xray')} className="px-3 py-1.5 rounded-lg bg-violet-500/20 border border-violet-500/35 text-violet-200">
                    Open in Forensic X-Ray
                  </button>
                  <button onClick={() => onNavigate('pixeldna')} className="px-3 py-1.5 rounded-lg bg-cyan-500/20 border border-cyan-500/35 text-cyan-200">
                    Inspect PixelDNA Overlays
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
