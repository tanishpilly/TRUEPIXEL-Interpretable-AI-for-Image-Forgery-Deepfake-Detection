import React, { useRef, useState } from 'react';
import { Loader2, Target } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { EmptyInvestigationState, InlineAlert, SectionHeader } from '../components/ShellComponents';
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
  const [region, setRegion] = useState({ x: 0.25, y: 0.22, w: 0.3, h: 0.3 });
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [method, setMethod] = useState('compare_all');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!investigation) {
    return <EmptyInvestigationState moduleName="Counterfactual Investigation" onNavigate={onNavigate} />;
  }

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
        eyebrow="Darkroom Probe · Perturbation Explainability"
        title="Counterfactual Investigation"
        subtitle="Drag directly over the specimen to select a suspicious region, apply one or all four masking strategies, rerun CASIA V2, and measure the resulting prediction shift."
      />

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-[#2A2723] border border-[#2A2723]">
        {/* Left: Interactive Region Selector */}
        <div className="lg:col-span-6 bg-[#0E0D0B] p-5 space-y-4">
          <div className="flex items-center justify-between text-[11px] font-mono border-b border-[#23201C] pb-2.5">
            <span className="uppercase tracking-[0.14em] text-[#D7D1C8]">01 · Select Region</span>
            <span className="text-[#C96A3A]">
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
            className="relative select-none overflow-hidden border border-[#2A2723] bg-[#0A0908] cursor-crosshair"
          >
            <img src={investigation.image_url} alt="Select region" className="w-full block pointer-events-none" />
            <div
              className="absolute border border-dashed border-[#C96A3A] bg-[#C96A3A]/15 pointer-events-none"
              style={{
                left: `${region.x * 100}%`,
                top: `${region.y * 100}%`,
                width: `${region.w * 100}%`,
                height: `${region.h * 100}%`,
              }}
            >
              <span className="absolute -top-5 left-0 bg-[#11100E]/90 border border-[#C96A3A]/60 px-1.5 py-0.5 text-[9px] font-mono text-[#E8A582] whitespace-nowrap">
                PROBE ROI
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <select
              value={method}
              onChange={(e) => setMethod(e.target.value)}
              className="bg-[#171512] border border-[#3C3731] px-3 py-2 text-xs text-[#F2EFE9] focus:outline-none focus:border-[#C96A3A]"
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
              className="px-4 py-2 bg-[#C96A3A] hover:bg-[#D87A4A] text-[11px] font-mono font-semibold uppercase tracking-[0.12em] text-[#11100E] disabled:opacity-50 inline-flex items-center gap-1.5 transition"
            >
              {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Target className="w-3.5 h-3.5" />}
              {running ? 'Running Probe…' : 'Run Probe'}
            </button>
          </div>
        </div>

        {/* Right: Delta Readout & Comparison */}
        <div className="lg:col-span-6 bg-[#171512] p-5 space-y-5">
          <div className="text-[11px] font-mono uppercase tracking-[0.14em] text-[#D7D1C8] border-b border-[#2A2723] pb-2.5">
            02 · Sensitivity Readout
          </div>
          {!latest ? (
            <div className="text-xs text-[#8E877D] py-20 text-center max-w-sm mx-auto leading-relaxed">
              Draw a bounding box across the specimen on the left, choose a masking strategy, and click <strong className="text-[#F2EFE9]">Run Probe</strong> to observe score shifts.
            </div>
          ) : (
            <>
              <div className="grid grid-cols-3 gap-px bg-[#2A2723] border border-[#2A2723] text-center">
                <div className="bg-[#13110F] p-3.5">
                  <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D]">Original</div>
                  <div className="text-2xl font-semibold font-mono text-[#F2EFE9] mt-1">
                    {(latest.original_prob * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] font-mono text-[#8E877D] mt-0.5">{latest.original_label}</div>
                </div>
                <div className="bg-[#13110F] p-3.5">
                  <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D]">Masked</div>
                  <div className="text-2xl font-semibold font-mono text-[#C96A3A] mt-1">
                    {(latest.masked_prob * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] font-mono text-[#8E877D] mt-0.5">{latest.masked_label}</div>
                </div>
                <div className="bg-[#13110F] p-3.5">
                  <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D]">Delta (Δp)</div>
                  <div
                    className={`text-2xl font-semibold font-mono mt-1 ${
                      latest.delta_prob < 0 ? 'text-[#9CC7A8]' : 'text-[#E0BC7A]'
                    }`}
                  >
                    {latest.delta_prob >= 0 ? '+' : ''}
                    {(latest.delta_prob * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] font-mono text-[#8E877D] mt-0.5">max shift</div>
                </div>
              </div>

              {latest.overlay_url && (
                <div className="bg-[#0A0908] border border-[#2A2723] p-2">
                  <img
                    src={latest.overlay_url}
                    alt="Masked preview"
                    className="w-full max-h-48 object-contain"
                  />
                </div>
              )}

              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 6, right: 8, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="2 3" stroke="#2A2723" vertical={false} />
                    <XAxis dataKey="method" tick={{ fill: '#9E978C', fontSize: 10 }} axisLine={{ stroke: '#2A2723' }} tickLine={false} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#70695F', fontSize: 10 }} axisLine={false} tickLine={false} />
                    <Tooltip
                      cursor={{ fill: 'rgba(242,239,233,0.04)' }}
                      contentStyle={{
                        background: '#171512',
                        border: '1px solid #3C3731',
                        borderRadius: '2px',
                        fontSize: 11.5,
                        color: '#F2EFE9',
                      }}
                    />
                    <Bar dataKey="original" name="Original %" fill="#5E5850" radius={[1, 1, 0, 0]} maxBarSize={24} />
                    <Bar dataKey="masked" name="Masked %" fill="#C96A3A" radius={[1, 1, 0, 0]} maxBarSize={24} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <p className="text-[12.5px] text-[#C8C0B5] leading-relaxed border-t border-[#2A2723] pt-3">
                {latest.explanation}
              </p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
