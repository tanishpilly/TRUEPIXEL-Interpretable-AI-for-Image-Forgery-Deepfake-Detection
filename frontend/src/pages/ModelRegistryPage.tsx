import React, { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { InlineAlert, SectionHeader } from '../components/ShellComponents';
import { api } from '../services/api';
import type { RegistryModel, RuntimeTelemetry } from '../types/forensics';

function statusBadge(status: string, loaded: boolean, modelStatus?: string, inferenceReady?: boolean) {
  if (loaded && (status === 'ready' || status === 'inference_ready')) {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#6F9E7E]/45 bg-[#5E8F6E]/12 text-[#9CC7A8] uppercase tracking-[0.08em]">LOADED · READY</span>;
  }
  if (modelStatus === 'available_onnx_subprocess' && inferenceReady) {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#6F9E7E]/45 bg-[#5E8F6E]/12 text-[#9CC7A8] uppercase tracking-[0.08em]">ONNX SUBPROCESS · READY</span>;
  }
  if (status === 'unloaded_lazy') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#C96A3A]/45 bg-[#C96A3A]/10 text-[#E8A582] uppercase tracking-[0.08em]">LAZY READY</span>;
  }
  if (status === 'disabled_resource_limit' || status === 'disabled') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#C48F3F]/50 bg-[#C48F3F]/12 text-[#E0BC7A] uppercase tracking-[0.08em]">UNAVAILABLE (MEMORY-GATED)</span>;
  }
  if (status === 'failed_to_load' || status === 'error') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#B84F4F]/50 bg-[#B84F4F]/12 text-[#E09393] uppercase tracking-[0.08em]">FAILED TO LOAD</span>;
  }
  if (status === 'planned' || status === 'not_installed') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#3C3731] bg-[#1E1B18] text-[#A39B90] uppercase tracking-[0.08em]">{status.replace(/_/g, ' ')}</span>;
  }
  return <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#C48F3F]/45 bg-[#C48F3F]/10 text-[#E0BC7A] uppercase tracking-[0.08em]">{status.replace(/_/g, ' ')}</span>;
}

export function ModelRegistryPage() {
  const [models, setModels] = useState<RegistryModel[]>([]);
  const [summary, setSummary] = useState<Record<string, number>>({});
  const [telemetry, setTelemetry] = useState<RuntimeTelemetry | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.modelsRegistry();
      setModels(data.models || []);
      setSummary(data.summary || {});
      setTelemetry(data.runtime_telemetry || null);
    } catch (e: any) {
      setError(e?.message || 'Unable to load model registry.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Multimodal V2 · Authoritative Catalog"
        title="Model Registry"
        subtitle="Real-time inventory of every TRUEPIXEL detector, lazy-loaded multimodal model, helper extractor, provenance verifier, and planned slot — with honest licensing and limitations."
        action={
          <button
            onClick={load}
            disabled={loading}
            className="px-3.5 py-2 bg-[#171512] border border-[#2A2723] hover:border-[#C96A3A] text-xs font-mono text-[#F2EFE9] inline-flex items-center gap-1.5"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} /> Refresh
          </button>
        }
      />

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-px bg-[#2A2723] border border-[#2A2723] font-mono">
        <div className="bg-[#171512] p-4">
          <div className="text-[9.5px] uppercase tracking-[0.14em] text-[#9E978C]">Registered</div>
          <div className="text-2xl font-semibold text-[#F2EFE9] mt-1">{summary.total_registered ?? models.length}</div>
        </div>
        <div className="bg-[#171512] p-4">
          <div className="text-[9.5px] uppercase tracking-[0.14em] text-[#9E978C]">Inference Ready</div>
          <div className="text-2xl font-semibold text-[#9CC7A8] mt-1">{summary.inference_ready ?? summary.loaded_now ?? 0}</div>
        </div>
        <div className="bg-[#171512] p-4">
          <div className="text-[9.5px] uppercase tracking-[0.14em] text-[#9E978C]">Lazy / RAM-Gated</div>
          <div className="text-2xl font-semibold text-[#C96A3A] mt-1">
            {(summary.lazy_available ?? 0) + (summary.disabled_resource_limit ?? 0)}
          </div>
        </div>
        <div className="bg-[#171512] p-4">
          <div className="text-[9.5px] uppercase tracking-[0.14em] text-[#9E978C]">Planned / Unavail.</div>
          <div className="text-2xl font-semibold text-[#E0BC7A] mt-1">{summary.unavailable_or_planned ?? 0}</div>
        </div>
        <div className="bg-[#171512] p-4 col-span-2 lg:col-span-1">
          <div className="text-[9.5px] uppercase tracking-[0.14em] text-[#9E978C]">Backend RSS</div>
          <div className="text-2xl font-semibold text-[#F2EFE9] mt-1">
            {telemetry?.process_rss_mb !== null && telemetry?.process_rss_mb !== undefined
              ? `${Math.round(telemetry.process_rss_mb)} MB`
              : '—'}
          </div>
          <div className="text-[9.5px] text-[#70695F] mt-0.5">
            {telemetry?.v2_lazy_models_enabled
              ? 'V2 lazy ON'
              : telemetry?.onnx_subprocess_v2_enabled
                ? 'ONNX FP32 subprocess ON (1 GB safe)'
                : 'V2 lazy OFF (1 GB guard)'}
          </div>
        </div>
      </div>

      <div className="border border-[#2A2723] divide-y divide-[#2A2723] bg-[#171512]">
        {models.map((m) => (
          <article key={m.id} className="p-5 space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="flex flex-wrap items-center gap-2 text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#C96A3A]">
                  <span>{m.modality}</span>
                  <span className="text-[#3C3731]">/</span>
                  <span className="text-[#9E978C]">{m.task}</span>
                </div>
                <h2 className="text-base font-semibold text-[#F2EFE9] mt-0.5">{m.model_name}</h2>
              </div>
              {statusBadge(m.inference_status, m.loaded, m.model_status, m.inference_ready)}
            </div>

            <dl className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-px bg-[#2A2723] border border-[#2A2723] text-[11px]">
              <div className="bg-[#13110F] p-2.5">
                <dt className="font-mono text-[9px] uppercase text-[#70695F]">Architecture</dt>
                <dd className="text-[#D7D1C8] mt-0.5">{m.architecture}</dd>
              </div>
              <div className="bg-[#13110F] p-2.5">
                <dt className="font-mono text-[9px] uppercase text-[#70695F]">License</dt>
                <dd className="text-[#F2EFE9] mt-0.5">{m.license}</dd>
              </div>
              <div className="bg-[#13110F] p-2.5">
                <dt className="font-mono text-[9px] uppercase text-[#70695F]">Hardware</dt>
                <dd className="text-[#D7D1C8] mt-0.5">{m.hardware_requirements}</dd>
              </div>
              <div className="bg-[#13110F] p-2.5">
                <dt className="font-mono text-[9px] uppercase text-[#70695F]">Weight Source</dt>
                <dd className="text-[#A39B90] font-mono text-[10px] mt-0.5 break-all">{m.weight_source}</dd>
              </div>
            </dl>

            <div className="flex flex-wrap gap-x-6 gap-y-1 text-[11px] text-[#9E978C]">
              <span><strong className="text-[#D7D1C8]">Model Status:</strong> {m.model_status || '—'}</span>
              <span><strong className="text-[#D7D1C8]">Runtime:</strong> {m.runtime_status || m.inference_status}</span>
              <span><strong className="text-[#D7D1C8]">Inputs:</strong> {m.supported_formats?.length ? m.supported_formats.join(', ') : 'N/A'}</span>
              {m.memory_requirements?.weights_mb !== null && m.memory_requirements?.weights_mb !== undefined && (
                <span><strong className="text-[#D7D1C8]">Weights:</strong> {m.memory_requirements.weights_mb} MB</span>
              )}
              {m.memory_requirements?.recommended_container_mb && (
                <span><strong className="text-[#D7D1C8]">Rec. RAM:</strong> {m.memory_requirements.recommended_container_mb} MB</span>
              )}
            </div>
            <div className="text-[11.5px] text-[#9E978C]">
              <strong className="text-[#D7D1C8]">Preprocessing:</strong> {m.preprocessing}
            </div>
            {m.error && <div className="text-[11px] font-mono text-[#E0BC7A]">{m.error}</div>}
            {m.limitations?.length > 0 && (
              <ul className="space-y-0.5 text-[11px] text-[#8E877D]">
                {m.limitations.map((l, i) => <li key={i}>— {l}</li>)}
              </ul>
            )}
          </article>
        ))}
      </div>
    </div>
  );
}
