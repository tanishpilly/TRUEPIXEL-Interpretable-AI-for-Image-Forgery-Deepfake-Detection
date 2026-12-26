import React, { useState } from 'react';
import { Columns2, Layers, ZoomIn, ZoomOut } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader } from '../components/ShellComponents';
import type { Investigation, PageId } from '../types/forensics';

interface LayerOpt {
  id: string;
  label: string;
  url: string;
  badge: string;
  badgeClass: string;
  note: string;
}

export function ForensicXRayPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  const [opacity, setOpacity] = useState(0.75);
  const [mode, setMode] = useState<'overlay' | 'sidebyside'>('overlay');
  const [zoom, setZoom] = useState(1);

  if (!investigation) return <EmptyInvestigationState moduleName="Forensic X-Ray" onNavigate={onNavigate} />;

  const layers: LayerOpt[] = [];
  for (const d of investigation.detectors) {
    if (d.heatmap_url) {
      layers.push({
        id: `det_${d.detector_name}`,
        label: `Grad-CAM (${d.detector_name})`,
        url: d.heatmap_url,
        badge: 'MODEL ATTENTION MAP',
        badgeClass: 'bg-violet-500/20 text-violet-200 border-violet-500/40',
        note: 'Highlights regions influencing the CNN tampered logit. NOT guaranteed pixel-level proof of manipulation.',
      });
    }
  }
  for (const f of investigation.forensics) {
    if (f.overlay_url) {
      const labelMap: Record<string, string> = {
        noise: 'Noise Residual Map',
        compression_ela: 'ELA Compression Map',
        edge: 'Edge / Sharpness Map',
        copy_move: 'Copy-Move ORB Matches',
      };
      layers.push({
        id: `dna_${f.test_name}`,
        label: labelMap[f.test_name] || f.test_name,
        url: f.overlay_url,
        badge: (f.map_type || 'EXPERIMENTAL ANOMALY MAP').replace(/_/g, ' ').toUpperCase(),
        badgeClass: 'bg-cyan-500/20 text-cyan-200 border-cyan-500/40',
        note: f.limitations?.[0] || 'Experimental signal-level anomaly indicator.',
      });
    }
  }
  if (investigation.ground_truth_mask_url) {
    layers.push({
      id: 'gt_mask',
      label: 'CASIA 2.0 Ground-Truth Mask',
      url: investigation.ground_truth_mask_url,
      badge: 'GROUND-TRUTH MASK',
      badgeClass: 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40',
      note: 'Reference dataset annotation mask provided strictly for scientific comparison on this held-out test sample.',
    });
  }

  const [selectedId, setSelectedId] = useState(layers[0]?.id || '');
  const activeLayer = layers.find((l) => l.id === selectedId) || layers[0];

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="INTERACTIVE VISUAL INSPECTION"
        title="Forensic X-Ray"
        subtitle="Inspect original pixels alongside Grad-CAM model attention maps, PixelDNA experimental anomaly overlays, and (when available) dataset ground-truth masks."
        action={
          <div className="flex items-center gap-2">
            <button
              onClick={() => setMode('overlay')}
              className={`px-3 py-1.5 rounded-lg text-xs inline-flex items-center gap-1.5 border ${
                mode === 'overlay' ? 'bg-violet-500/25 border-violet-400 text-white' : 'glass-panel text-slate-300'
              }`}
            >
              <Layers className="w-3.5 h-3.5" /> Overlay
            </button>
            <button
              onClick={() => setMode('sidebyside')}
              className={`px-3 py-1.5 rounded-lg text-xs inline-flex items-center gap-1.5 border ${
                mode === 'sidebyside' ? 'bg-violet-500/25 border-violet-400 text-white' : 'glass-panel text-slate-300'
              }`}
            >
              <Columns2 className="w-3.5 h-3.5" /> Side-by-Side
            </button>
          </div>
        }
      />

      {/* Layer selector tabs */}
      <div className="flex flex-wrap gap-2">
        {layers.map((l) => (
          <button
            key={l.id}
            onClick={() => setSelectedId(l.id)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition ${
              activeLayer?.id === l.id
                ? 'bg-cyan-500/20 border-cyan-400 text-cyan-100'
                : 'glass-panel text-slate-300 hover:border-slate-500'
            }`}
          >
            {l.label}
          </button>
        ))}
      </div>

      {activeLayer && (
        <div className="glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <span className={`text-[10px] font-mono px-2.5 py-1 rounded-full border ${activeLayer.badgeClass}`}>
                {activeLayer.badge}
              </span>
              <span className="text-xs text-slate-300">{activeLayer.note}</span>
            </div>
            <div className="flex items-center gap-3 text-xs text-slate-300">
              {mode === 'overlay' && (
                <label className="flex items-center gap-2">
                  <span>Opacity {Math.round(opacity * 100)}%</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={opacity}
                    onChange={(e) => setOpacity(parseFloat(e.target.value))}
                    className="w-24 accent-cyan-400"
                  />
                </label>
              )}
              <button onClick={() => setZoom((z) => Math.max(1, +(z - 0.25).toFixed(2)))} className="p-1.5 rounded bg-slate-800 hover:bg-slate-700"><ZoomOut className="w-3.5 h-3.5" /></button>
              <span className="font-mono w-10 text-center">{Math.round(zoom * 100)}%</span>
              <button onClick={() => setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)))} className="p-1.5 rounded bg-slate-800 hover:bg-slate-700"><ZoomIn className="w-3.5 h-3.5" /></button>
            </div>
          </div>

          {mode === 'overlay' ? (
            <div className="bg-black/80 rounded-xl border border-slate-800 overflow-auto max-h-[520px] flex justify-center items-center p-4">
              <div className="relative inline-block origin-center transition-transform" style={{ transform: `scale(${zoom})` }}>
                <img src={investigation.image_url} alt="Original" className="max-h-[460px] rounded-lg block" />
                <img
                  src={activeLayer.url}
                  alt={activeLayer.label}
                  className="max-h-[460px] rounded-lg absolute inset-0 w-full h-full object-fill pointer-events-none"
                  style={{ opacity }}
                />
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="bg-black/80 rounded-xl border border-slate-800 p-3 text-center">
                <div className="text-[11px] font-mono text-slate-400 mb-2">ORIGINAL (UNMODIFIED)</div>
                <img src={investigation.image_url} alt="Original" className="max-h-[420px] mx-auto rounded-lg" style={{ transform: `scale(${zoom})` }} />
              </div>
              <div className="bg-black/80 rounded-xl border border-slate-800 p-3 text-center">
                <div className="text-[11px] font-mono text-cyan-300 mb-2">{activeLayer.label.toUpperCase()}</div>
                <img src={activeLayer.url} alt={activeLayer.label} className="max-h-[420px] mx-auto rounded-lg" style={{ transform: `scale(${zoom})` }} />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
