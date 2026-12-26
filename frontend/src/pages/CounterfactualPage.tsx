import React, { useRef, useState } from 'react';
import { Loader2, Target } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { EmptyInvestigationState, SectionHeader } from '../components/ShellComponents';
import { api } from '../services/api';
import type { Investigation, PageId } from '../types/forensics';

export function CounterfactualPage({
  investigation,
  onUpdated,
  onNavigate,
}: {
  investigation: Investigation | null;
  onUpdated: (inv: Investigation) => void;
  onNavigate: (p: PageId) => void;
}) {
  const boxRef = useRef<HTMLDivElement>(null);
  const [region, setRegion] = useState({ x: 0.25, y: 0.22, w: 0.30, h: 0.30 });
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [method, setMethod] = useState('compare_all');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!investigation) return <EmptyInvestigationState moduleName="Counterfactual Investigation" onNavigate={onNavigate} />;

  const latest = investigation.counterfactuals?.[investigation.counterfactuals.length - 1] || null;

  const relPos = (e: React.MouseEvent) => {
    const rect = boxRef.current!.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
  };

  const handleRun = async () => {
    setError(null);
    setRunning(true);
    try {
      const res = await api.runCounterfactual(investigation.id, region, method, 'forgery_detector');
      onUpdated(res.investigation);
    } catch (e: any) {
      setError(e.message || 'Counterfactual experiment failed.');
    } finally {
      setRunning(false);
    }
  };

  const chartData = (latest?.comparisons || []).map((c) => ({
    method: c.mask_method,
    masked: +(c.masked_prob * 100).toFixed(1),
    original: +(latest!.original_prob * 100).toFixed(1),
  }));

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="FLAGSHIP INNOVATION 3 • PERTURBATION EXPLAINABILITY"
        title="Counterfactual Investigation"
        subtitle="Click and drag directly on the image to select a suspicious region, mask it with one or four masking strategies, rerun the classifier, and inspect the prediction shift."
      />

      {error && <div className="rounded-xl bg-rose-500/15 border border-rose-500/35 px-4 py-3 text-sm text-rose-200">{error}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-white">1. Drag to Select Region</span>
            <span className="font-mono text-cyan-300">
              x={region.x.toFixed(2)} y={region.y.toFixed(2)} w={region.w.toFixed(2)} h={region.h.toFixed(2)}
            </span>
          </div>

          <div
            ref={boxRef}
            onMouseDown={(e) => {
              const p = relPos(e);
              setDragStart(p);
              setRegion({ x: p.x, y: p.y, w: 0.04, h: 0.04 });
            }}
            onMouseMove={(e) => {
              if (!dragStart) return;
              const p = relPos(e);
              const x = Math.min(dragStart.x, p.x);
              const y = Math.min(dragStart.y, p.y);
              setRegion({
                x: +x.toFixed(3),
                y: +y.toFixed(3),
                w: +Math.max(0.04, Math.abs(p.x - dragStart.x)).toFixed(3),
                h: +Math.max(0.04, Math.abs(p.y - dragStart.y)).toFixed(3),
              });
            }}
            onMouseUp={() => setDragStart(null)}
            onMouseLeave={() => setDragStart(null)}
            className="relative select-none rounded-xl overflow-hidden border border-slate-700 bg-black cursor-crosshair"
          >
            <img src={investigation.image_url} alt="Select region" className="w-full block pointer-events-none" />
            <div
              className="absolute border-2 border-cyan-400 bg-cyan-400/20 shadow-[0_0_20px_rgba(6,182,212,0.45)] pointer-events-none"
              style={{
                left: `${region.x * 100}%`,
                top: `${region.y * 100}%`,
                width: `${region.w * 100}%`,
                height: `${region.h * 100}%`,
              }}
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-200"
            >
              <option value="compare_all">Compare All 4 Mask Methods</option>
              <option value="blur">Gaussian Blur</option>
              <option value="mean_fill">Mean Color Fill</option>
              <option value="noise_fill">Statistical Noise Fill</option>
              <option value="gray_patch">Neutral Gray Patch</option>
            </select>
            <button
              onClick={handleRun}
              disabled={running}
              className="px-4 py-2 rounded-lg bg-gradient-to-r from-violet-600 to-cyan-500 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50 inline-flex items-center gap-1.5"
            >
              {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Target className="w-3.5 h-3.5" />}
              {running ? 'Testing Perturbation…' : 'Run Counterfactual Probe'}
            </button>
          </div>
        </div>

        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="text-sm font-semibold text-white">2. Perturbation Sensitivity Results</div>
          {!latest ? (
            <div className="text-xs text-slate-400 py-16 text-center">
              Select a box on the left and click <strong>Run Counterfactual Probe</strong> to compare the original prediction against masked versions.
            </div>
          ) : (
            <>
              <div className="grid grid-cols-3 gap-3 text-center">
                <div className="rounded-xl bg-slate-900 border border-slate-800 p-3">
                  <div className="text-[10px] font-mono text-slate-400">ORIGINAL</div>
                  <div className="text-xl font-bold font-mono text-white">{(latest.original_prob * 100).toFixed(1)}%</div>
                  <div className="text-[10px] text-slate-400">{latest.original_label}</div>
                </div>
                <div className="rounded-xl bg-slate-900 border border-slate-800 p-3">
                  <div className="text-[10px] font-mono text-slate-400">MASKED</div>
                  <div className="text-xl font-bold font-mono text-cyan-300">{(latest.masked_prob * 100).toFixed(1)}%</div>
                  <div className="text-[10px] text-slate-400">{latest.masked_label}</div>
                </div>
                <div className="rounded-xl bg-slate-900 border border-slate-800 p-3">
                  <div className="text-[10px] font-mono text-slate-400">DELTA (Δp)</div>
                  <div className={`text-xl font-bold font-mono ${latest.delta_prob < 0 ? 'text-emerald-300' : 'text-amber-300'}`}>
                    {latest.delta_prob >= 0 ? '+' : ''}{(latest.delta_prob * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] text-slate-400">max shift</div>
                </div>
              </div>

              {latest.overlay_url && (
                <img src={latest.overlay_url} alt="Masked preview" className="w-full max-h-48 object-contain rounded-xl border border-slate-700 bg-black" />
              )}

              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="method" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#94A3B8', fontSize: 10 }} />
                    <Tooltip contentStyle={{ background: '#0F172A', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }} />
                    <Bar dataKey="original" name="Original %" fill="#64748B" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="masked" name="Masked %" fill="#8B5CF6" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <p className="text-xs text-slate-300 leading-relaxed">{latest.explanation}</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
