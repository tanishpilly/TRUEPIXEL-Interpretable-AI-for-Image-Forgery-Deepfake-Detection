import React, { useRef, useState } from 'react';
import { AlertTriangle, Cpu, Download, FileImage, Loader2, ScanLine, Shield, UploadCloud } from 'lucide-react';
import { ForensicStructurePanel } from '../components/ForensicStructurePanel';
import { InlineAlert, SectionHeader } from '../components/ShellComponents';
import { api } from '../services/api';
import type { MultimodalCase } from '../types/forensics';

export function GeneratorAttributionPage({
  v2LazyEnabled = true,
  onnxSubprocessEnabled = false,
}: {
  v2LazyEnabled?: boolean;
  onnxSubprocessEnabled?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MultimodalCase | null>(null);

  const stageFile = (f: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  };

  const runAttribution = async () => {
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    try {
      const data = await api.analyzeGeneratorAttribution(file);
      setResult(data);
    } catch (e: any) {
      setError(e?.message || 'Generator attribution failed.');
    } finally {
      setBusy(false);
    }
  };

  const exportPdf = async () => {
    if (!result) return;
    try {
      const meta = await api.exportMultimodalReport(result.id, 'pdf');
      window.open(meta.download_url, '_blank');
    } catch (e: any) {
      setError(e?.message || 'Report export failed.');
    }
  };

  const r = result?.result || {};
  const ranked: { raw_class: string; display_name: string; probability: number }[] = r.ranked_predictions || [];
  const evidence: { source: string; finding: string; note?: string }[] = r.supporting_evidence || [];
  const unsupported: string[] = r.unsupported_generators || [];
  const isUnknown = (result?.final_verdict || '').toUpperCase().includes('UNKNOWN');

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Multimodal V2 · Origin Attribution"
        title="Generator Attribution"
        subtitle="Investigates which AI generator family may have produced an image using NYUAD-ComNets ViT-Base (Apache-2.0), EXIF/PNG metadata, C2PA credentials, and watermark checks. Strictly separate from binary AI detection and manipulation detection."
      />

      {!v2LazyEnabled && !onnxSubprocessEnabled && (
        <InlineAlert tone="warn">
          Pretrained ViT generator attribution weights are currently unavailable in this runtime due to memory constraints. Metadata, EXIF, C2PA signature verification, and SynthID status still execute live.
        </InlineAlert>
      )}
      {!v2LazyEnabled && onnxSubprocessEnabled && (
        <InlineAlert tone="info">
          Running live <strong>NYUAD-ComNets FP32 ONNX</strong> inference inside an isolated memory-bounded subprocess (zero PyTorch in main process, 1 GB container safe). Metadata, EXIF, C2PA verification, and SynthID status run alongside neural attribution.
        </InlineAlert>
      )}

      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.tif,.tiff,.bmp,.webp"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) stageFile(f);
          e.target.value = '';
        }}
      />

      <div
        onClick={() => !busy && inputRef.current?.click()}
        className="border border-dashed border-[#3C3731] hover:border-[#C96A3A] bg-[#151310] px-6 py-8 text-center cursor-pointer transition"
      >
        <UploadCloud className="w-5 h-5 text-[#C96A3A] mx-auto mb-2" />
        <div className="text-sm font-medium text-[#F2EFE9]">
          {file ? `Selected: ${file.name}` : 'Click to upload an image for generator-origin attribution'}
        </div>
        <div className="text-[11px] font-mono text-[#7E776D] mt-1">
          Supported model classes: OpenAI DALL-E · Stable Diffusion · Real (others return UNKNOWN / INCONCLUSIVE)
        </div>
      </div>

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      {previewUrl && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-[#2A2723] border border-[#2A2723]">
          <div className="lg:col-span-6 bg-[#0E0D0B] p-5 flex items-center justify-center">
            <img src={previewUrl} alt="Specimen" className="max-h-[380px] object-contain" />
          </div>
          <div className="lg:col-span-6 bg-[#171512] p-5 flex flex-col justify-between gap-4">
            <div className="space-y-3">
              <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#C96A3A] flex items-center gap-1.5">
                <FileImage className="w-3.5 h-3.5" /> Attribution Scope
              </div>
              <p className="text-xs text-[#B8B0A5] leading-relaxed">
                This module runs <code className="font-mono text-[#F2EFE9]">NYUAD-ComNets/NYUAD_AI-generated_images_detector</code>{' '}
                (Apache-2.0, ViT-Base) alongside container metadata and C2PA signature verification. First run may take ~15–30 seconds on CPU if lazy-loading weights.
              </p>
              <div className="bg-[#13110F] border border-[#2A2723] p-3 text-[11px] text-[#E0BC7A] space-y-1">
                <div className="font-mono uppercase text-[9.5px] tracking-[0.14em]">Not directly attributable</div>
                <p>Midjourney, Google Imagen, FLUX, and newer closed models are NOT represented in this checkpoint and are reported as UNKNOWN / INCONCLUSIVE when uncertain or flagged in metadata.</p>
              </div>
            </div>
            <button
              onClick={runAttribution}
              disabled={busy}
              className="w-full py-3 bg-[#C96A3A] hover:bg-[#D87A4A] text-[#11100E] font-mono text-xs font-semibold uppercase tracking-[0.14em] inline-flex items-center justify-center gap-2 disabled:opacity-50 transition"
            >
              {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <ScanLine className="w-4 h-4" />}
              {busy ? 'Attributing Origin…' : 'Run Generator Attribution'}
            </button>
          </div>
        </div>
      )}

      {result && (
        <div className="space-y-5">
          {/* Ruling */}
          <div className={`${isUnknown ? 'verdict-panel-inconclusive' : 'lab-panel border-l-[3px] border-l-[#C96A3A]'} p-6 flex flex-wrap items-start justify-between gap-4`}>
            <div className="space-y-1.5 max-w-3xl">
              <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                Attribution Assessment · {result.id} · AUTHENTICITY: {r.authenticity_status || 'NOT ESTABLISHED'}
              </div>
              <h2 className={`font-editorial text-4xl leading-none ${isUnknown ? 'text-[#E0BC7A]' : 'text-[#F2EFE9]'}`}>
                {result.final_verdict}
              </h2>
              {r.predicted_class && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-px bg-[#2A2723] border border-[#2A2723] font-mono text-[10.5px] mt-3">
                  <div className="bg-[#14120F] px-3 py-2">
                    <div className="text-[9px] text-[#7E776D] uppercase">Predicted Class</div>
                    <div className="text-[#F2EFE9] font-semibold mt-0.5">{r.predicted_class}</div>
                  </div>
                  <div className="bg-[#14120F] px-3 py-2">
                    <div className="text-[9px] text-[#7E776D] uppercase">Model-Class Score</div>
                    <div className="text-[#E0BC7A] font-semibold mt-0.5">
                      {result.primary_score !== null ? `${(result.primary_score * 100).toFixed(1)}% (uncal.)` : 'N/A'}
                    </div>
                  </div>
                  <div className="bg-[#14120F] px-3 py-2">
                    <div className="text-[9px] text-[#7E776D] uppercase">Authenticity</div>
                    <div className="text-[#E09393] font-semibold mt-0.5">{r.authenticity_status || 'NOT ESTABLISHED'}</div>
                  </div>
                  <div className="bg-[#14120F] px-3 py-2">
                    <div className="text-[9px] text-[#7E776D] uppercase">Scope</div>
                    <div className="text-[#B8B0A5] mt-0.5">3-class closed set</div>
                  </div>
                </div>
              )}
              <p className="text-[13px] text-[#C8C0B5] leading-relaxed pt-1">{result.summary}</p>
            </div>
            <button
              onClick={exportPdf}
              className="px-4 py-2 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A] text-xs font-mono text-[#F2EFE9] inline-flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5 text-[#C96A3A]" /> PDF Report
            </button>
          </div>

          <ForensicStructurePanel structure={r.forensic_structure} verdict={result.final_verdict} />

          {/* Ranked Scores */}
          {ranked.length > 0 && (
            <div className="lab-panel p-6 space-y-4">
              <div className="flex items-center justify-between border-b border-[#2A2723] pb-2.5">
                <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C] inline-flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-[#C96A3A]" /> Ranked Model-Class Scores (Uncalibrated Softmax)
                </span>
                <span className="text-[10px] font-mono text-[#70695F]">{result.model_version}</span>
              </div>
              <div className="space-y-3">
                {ranked.map((item) => (
                  <div key={item.raw_class} className="space-y-1">
                    <div className="flex justify-between text-xs font-mono">
                      <span className="text-[#F2EFE9]">{item.display_name}</span>
                      <span className="text-[#C96A3A] font-semibold">{(item.probability * 100).toFixed(2)}%</span>
                    </div>
                    <div className="h-2 bg-[#23201C]">
                      <div className="h-full bg-[#C96A3A]" style={{ width: `${Math.max(2, item.probability * 100)}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Evidence Ledger */}
          <div className="lab-panel divide-y divide-[#23201C]">
            <div className="px-5 py-3 bg-[#13110F] text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C] inline-flex items-center gap-1.5 w-full">
              <Shield className="w-3.5 h-3.5 text-[#C96A3A]" /> Supporting Metadata, Provenance &amp; Watermark Checks
            </div>
            {evidence.map((ev, i) => (
              <div key={i} className="p-4 space-y-1 text-xs">
                <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#C96A3A]">{ev.source}</div>
                <div className="text-[#F2EFE9]">{ev.finding}</div>
                {ev.note && <div className="text-[#8E877D] text-[11px]">{ev.note}</div>}
              </div>
            ))}
          </div>

          {unsupported.length > 0 && (
            <div className="bg-[#1B1711] border border-[#C48F3F]/35 p-4 text-xs text-[#E3C68F] flex items-start gap-2.5">
              <AlertTriangle className="w-4 h-4 text-[#C99646] shrink-0 mt-0.5" />
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.14em] mb-1">Unsupported Generators</div>
                <ul className="space-y-0.5 text-[11px]">{unsupported.map((u, i) => <li key={i}>— {u}</li>)}</ul>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
