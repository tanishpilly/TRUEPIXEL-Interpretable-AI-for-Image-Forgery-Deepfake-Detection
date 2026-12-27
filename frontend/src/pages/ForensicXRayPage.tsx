import React, { useMemo } from 'react';
import { Columns2, Layers, ZoomIn, ZoomOut } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader } from '../components/ShellComponents';
import { useWorkspaceState } from '../context/WorkspaceStateContext';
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
  const {
    xrayOpacity: opacity,
    setXrayOpacity: setOpacity,
    xrayMode: mode,
    setXrayMode: setMode,
    xrayZoom: zoom,
    setXrayZoom: setZoom,
    xraySelectedId: selectedId,
    setXraySelectedId: setSelectedId,
  } = useWorkspaceState();

  const layers: LayerOpt[] = useMemo(() => {
    if (!investigation) return [];
    const list: LayerOpt[] = [];
    for (const d of investigation.detectors) {
      if (d.heatmap_url) {
        list.push({
          id: `det_${d.detector_name}`,
          label: `Grad-CAM (${d.detector_name})`,
          url: d.heatmap_url,
          badge: 'MODEL ATTENTION MAP',
          badgeClass: 'bg-[#C96A3A]/12 text-[#E8A582] border-[#C96A3A]/45',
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
        list.push({
          id: `dna_${f.test_name}`,
          label: labelMap[f.test_name] || f.test_name,
          url: f.overlay_url,
          badge: (f.map_type || 'EXPERIMENTAL ANOMALY MAP').replace(/_/g, ' ').toUpperCase(),
          badgeClass: 'bg-[#2A2723]/60 text-[#D7D1C8] border-[#3C3731]',
          note: f.limitations?.[0] || 'Experimental signal-level anomaly indicator.',
        });
      }
    }
    if (investigation.ground_truth_mask_url) {
      list.push({
        id: 'gt_mask',
        label: 'CASIA 2.0 Ground-Truth Mask',
        url: investigation.ground_truth_mask_url,
        badge: 'GROUND-TRUTH MASK',
        badgeClass: 'bg-[#5E8F6E]/14 text-[#9CC7A8] border-[#6F9E7E]/45',
        note: 'Reference dataset annotation mask provided strictly for scientific comparison on this held-out test sample.',
      });
    }
    return list;
  }, [investigation]);

  if (!investigation) {
    return <EmptyInvestigationState moduleName="Forensic X-Ray" onNavigate={onNavigate} />;
  }

  const activeLayer = layers.find((l) => l.id === selectedId) || layers[0];

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="Optical Light Table · Layer Inspection"
        title="Forensic X-Ray"
        subtitle="Examine unmodified pixels against Grad-CAM model attention maps, PixelDNA anomaly overlays, and dataset ground-truth masks when available."
        action={
          <div className="flex items-center border border-[#2A2723] bg-[#13110F]">
            <button
              onClick={() => setMode('overlay')}
              className={`px-3.5 py-2 text-xs font-mono uppercase tracking-[0.08em] inline-flex items-center gap-1.5 transition ${
                mode === 'overlay'
                  ? 'bg-[#C96A3A] text-[#11100E] font-semibold'
                  : 'text-[#9E978C] hover:text-[#F2EFE9]'
              }`}
            >
              <Layers className="w-3.5 h-3.5" /> Overlay
            </button>
            <button
              onClick={() => setMode('sidebyside')}
              className={`px-3.5 py-2 text-xs font-mono uppercase tracking-[0.08em] inline-flex items-center gap-1.5 transition border-l border-[#2A2723] ${
                mode === 'sidebyside'
                  ? 'bg-[#C96A3A] text-[#11100E] font-semibold'
                  : 'text-[#9E978C] hover:text-[#F2EFE9]'
              }`}
            >
              <Columns2 className="w-3.5 h-3.5" /> Split View
            </button>
          </div>
        }
      />

      {/* Layer Selector Rail */}
      <div className="flex flex-wrap gap-1.5 border-b border-[#2A2723] pb-4">
        {layers.map((l) => {
          const isActive = activeLayer?.id === l.id;
          return (
            <button
              key={l.id}
              onClick={() => setSelectedId(l.id)}
              className={`px-3 py-1.5 text-[11.5px] border transition ${
                isActive
                  ? 'bg-[#1E1B18] border-[#C96A3A] text-[#F2EFE9] font-medium'
                  : 'bg-[#171512] border-[#2A2723] text-[#9E978C] hover:text-[#F2EFE9] hover:border-[#3C3731]'
              }`}
            >
              {l.label}
            </button>
          );
        })}
      </div>

      {activeLayer ? (
        <div className="border border-[#2A2723] bg-[#0D0C0A]">
          {/* Control & Annotation Bar */}
          <div className="px-5 py-3.5 bg-[#171512] border-b border-[#2A2723] flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3 min-w-0">
              <span className={`text-[9.5px] font-mono px-2 py-0.5 border tracking-[0.1em] ${activeLayer.badgeClass}`}>
                {activeLayer.badge}
              </span>
              <span className="text-xs text-[#A39B90] leading-snug">{activeLayer.note}</span>
            </div>

            <div className="flex items-center gap-4 text-[11px] font-mono text-[#D7D1C8] shrink-0">
              {mode === 'overlay' && (
                <label className="flex items-center gap-2.5">
                  <span className="text-[#8E877D]">Opacity {Math.round(opacity * 100)}%</span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={opacity}
                    onChange={(e) => setOpacity(parseFloat(e.target.value))}
                    className="w-24 lab-range"
                  />
                </label>
              )}
              <div className="flex items-center border border-[#2A2723] bg-[#13110F]">
                <button
                  onClick={() => setZoom((z) => Math.max(1, +(z - 0.25).toFixed(2)))}
                  className="p-1.5 text-[#9E978C] hover:text-[#F2EFE9] hover:bg-[#1E1B18]"
                  aria-label="Zoom out"
                >
                  <ZoomOut className="w-3.5 h-3.5" />
                </button>
                <span className="w-12 text-center text-[10.5px] border-x border-[#2A2723] py-1">
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  onClick={() => setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)))}
                  className="p-1.5 text-[#9E978C] hover:text-[#F2EFE9] hover:bg-[#1E1B18]"
                  aria-label="Zoom in"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>

          {/* Spacious Viewing Stage */}
          {mode === 'overlay' ? (
            <div className="overflow-auto min-h-[420px] max-h-[640px] flex justify-center items-center p-6 sm:p-10 bg-[#0A0908]">
              <div className="relative inline-block origin-center transition-transform" style={{ transform: `scale(${zoom})` }}>
                <img src={investigation.image_url} alt="Original" className="max-h-[540px] block" />
                <img
                  src={activeLayer.url}
                  alt={activeLayer.label}
                  className="max-h-[540px] absolute inset-0 w-full h-full object-fill pointer-events-none"
                  style={{ opacity }}
                />
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-[#2A2723] bg-[#0A0908]">
              <div className="p-6 text-center space-y-3 overflow-auto">
                <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#8E877D]">
                  Plate A · Original (Unmodified)
                </div>
                <img
                  src={investigation.image_url}
                  alt="Original"
                  className="max-h-[480px] mx-auto transition-transform"
                  style={{ transform: `scale(${zoom})` }}
                />
              </div>
              <div className="p-6 text-center space-y-3 overflow-auto">
                <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#C96A3A]">
                  Plate B · {activeLayer.label}
                </div>
                <img
                  src={activeLayer.url}
                  alt={activeLayer.label}
                  className="max-h-[480px] mx-auto transition-transform"
                  style={{ transform: `scale(${zoom})` }}
                />
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="lab-panel p-10 text-center text-xs text-[#8E877D] font-mono">
          No overlay layers available for this specimen.
        </div>
      )}
    </div>
  );
}
