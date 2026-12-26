import React, { useRef, useState } from 'react';
import { AudioLines, Download, Loader2, ScanLine, UploadCloud } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ForensicStructurePanel } from '../components/ForensicStructurePanel';
import { InlineAlert, SectionHeader } from '../components/ShellComponents';
import { api } from '../services/api';
import type { MultimodalCase } from '../types/forensics';

const ALLOWED_AUDIO_EXTS = ['.wav', '.mp3', '.m4a', '.flac', '.ogg'];
const MAX_AUDIO_BYTES = 30 * 1024 * 1024;

export function AudioForensicsPage({ v2LazyEnabled = true }: { v2LazyEnabled?: boolean }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MultimodalCase | null>(null);

  const stageFile = (f: File) => {
    const lower = f.name.toLowerCase();
    if (!ALLOWED_AUDIO_EXTS.some((ext) => lower.endsWith(ext))) {
      setError(`Unsupported audio format. Allowed: ${ALLOWED_AUDIO_EXTS.join(', ').toUpperCase()}.`);
      return;
    }
    if (f.size === 0) {
      setError('Selected audio file is empty (0 bytes).');
      return;
    }
    if (f.size > MAX_AUDIO_BYTES) {
      setError(`Audio file exceeds 30 MB limit (${(f.size / (1024 * 1024)).toFixed(1)} MB).`);
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  };

  const runAudio = async () => {
    if (!file || busy) return;
    setBusy(true);
    setError(null);
    try {
      const data = await api.analyzeAudio(file);
      setResult(data);
    } catch (e: any) {
      setError(e?.message || 'Audio analysis failed.');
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
  const am = r.audio_metadata || {};
  const ac = r.acoustic_features || {};
  const segs: any[] = r.segments || [];
  const segChart = segs
    .filter((s) => s.synthetic_score !== null && s.synthetic_score !== undefined)
    .map((s) => ({
      window: `${s.start_sec}–${s.end_sec}s`,
      score: +(s.synthetic_score * 100).toFixed(1),
      suspicious: s.suspicious,
    }));

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Multimodal V2 · Synthetic Speech & Anti-Spoofing"
        title="Audio Forensics"
        subtitle="Runs MIT AASIST ONNX (1.54 MB, ONNX Runtime — no PyTorch) safely inside 1 GB RAM, plus optional Wav2Vec2-V2 (Apache-2.0) when enabled. Never uses Whisper/ASR transcripts as authenticity evidence."
      />

      {!v2LazyEnabled && (
        <InlineAlert tone="warn">
          AASIST ONNX (1.54 MB, MIT) runs locally via ONNX Runtime without PyTorch. The larger Wav2Vec2-V2 model (361 MB) remains disabled under TRUEPIXEL_ENABLE_V2_MODELS=0. Note: AASIST is an ASVspoof2019 lab baseline (0.83% in-domain EER vs. 43.01% InTheWild EER) and does NOT detect every AI-generated voice.
        </InlineAlert>
      )}

      <input
        ref={inputRef}
        type="file"
        accept=".wav,.mp3,.m4a,.flac,.ogg"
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
          {file ? `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)` : 'Click to upload audio (WAV, MP3, M4A, FLAC, OGG · max 30 MB)'}
        </div>
      </div>

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      {previewUrl && (
        <div className="lab-panel p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex-1 space-y-2">
            <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#C96A3A] inline-flex items-center gap-1.5">
              <AudioLines className="w-3.5 h-3.5" /> Audio Preview
            </div>
            <audio src={previewUrl} controls className="w-full" />
          </div>
          <button
            onClick={runAudio}
            disabled={busy}
            className="px-6 py-3 bg-[#C96A3A] hover:bg-[#D87A4A] text-[#11100E] font-mono text-xs font-semibold uppercase tracking-[0.14em] inline-flex items-center justify-center gap-2 disabled:opacity-50 shrink-0 transition"
          >
            {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <ScanLine className="w-4 h-4" />}
            {busy ? 'Analyzing Audio…' : 'Analyze Audio'}
          </button>
        </div>
      )}

      {result && (
        <div className="space-y-6">
          <div className={`${(result.final_verdict || '').includes('SYNTHETIC') || (result.final_verdict || '').includes('SPOOFED') ? 'verdict-panel-ai' : 'verdict-panel-inconclusive'} p-6 flex flex-wrap items-start justify-between gap-4`}>
            <div className="space-y-1.5 max-w-3xl">
              <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                Audio Assessment · {result.id}{r.engine_used ? ` · ${r.engine_used.toUpperCase()}` : ''} · AUTHENTICITY: {r.authenticity_status || 'NOT ESTABLISHED'}
              </div>
              <h2 className="font-editorial text-4xl text-[#F2EFE9] leading-none">{result.final_verdict}</h2>
              <p className="text-[13px] text-[#D7D1C8] leading-relaxed pt-1">{result.summary}</p>
            </div>
            <button onClick={exportPdf} className="px-4 py-2 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A] text-xs font-mono text-[#F2EFE9] inline-flex items-center gap-1.5">
              <Download className="w-3.5 h-3.5 text-[#C96A3A]" /> PDF Report
            </button>
          </div>

          <ForensicStructurePanel structure={r.forensic_structure} verdict={result.final_verdict} />

          {r.aasist_onnx && r.aasist_onnx.status === 'completed' && (
            <div className="bg-[#1B1711] border border-[#C48F3F]/35 p-4 space-y-2 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-[#E0BC7A]">
                  AASIST ONNX (MIT · 1.54 MB · {r.aasist_onnx.runtime}) — Lab vs. Real-World Context
                </span>
                <span className="font-mono text-[#F2EFE9]">
                  Spoof: {(r.aasist_onnx.spoof_probability * 100).toFixed(1)}% · Bona fide: {(r.aasist_onnx.bonafide_probability * 100).toFixed(1)}% · {r.aasist_onnx.inference_ms} ms
                </span>
              </div>
              <p className="text-[11px] text-[#E3C68F] leading-relaxed">{r.aasist_onnx.domain_caveat}</p>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-px bg-[#2A2723] border border-[#2A2723] font-mono text-[10px]">
                <div className="bg-[#14120F] px-2.5 py-1.5"><span className="text-[#7E776D]">ASVspoof2019 LA (lab):</span> <span className="text-[#9CC7A8]">0.83% EER</span></div>
                <div className="bg-[#14120F] px-2.5 py-1.5"><span className="text-[#7E776D]">ASVspoof2021 LA:</span> <span className="text-[#E0BC7A]">12.35% EER</span></div>
                <div className="bg-[#14120F] px-2.5 py-1.5"><span className="text-[#7E776D]">InTheWild (real):</span> <span className="text-[#E09393]">43.01% EER</span></div>
                <div className="bg-[#14120F] px-2.5 py-1.5"><span className="text-[#7E776D]">DeepVoice:</span> <span className="text-[#E09393]">46.02% EER</span></div>
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-px bg-[#2A2723] border border-[#2A2723] font-mono text-xs">
            {[
              ['Duration', am.duration_seconds !== undefined ? `${am.duration_seconds}s` : '—'],
              ['Orig. SR', am.original_sample_rate ? `${am.original_sample_rate} Hz` : '—'],
              ['Channels', am.original_channels ?? '—'],
              ['Synthetic Score', result.primary_score !== null ? `${(result.primary_score * 100).toFixed(1)}%` : 'N/A'],
              ['RMS Energy', ac.rms_energy ?? '—'],
              ['Centroid (Hz)', ac.spectral_centroid_hz ?? '—'],
            ].map(([k, v]) => (
              <div key={k as string} className="bg-[#171512] p-3.5">
                <div className="text-[9px] uppercase tracking-[0.12em] text-[#7E776D]">{k}</div>
                <div className="text-sm font-semibold text-[#F2EFE9] mt-1">{v}</div>
              </div>
            ))}
          </div>

          {/* Waveform & Spectrogram Plates */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {r.waveform_url && (
              <div className="lab-panel p-4 space-y-2">
                <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">Waveform (16 kHz Mono)</div>
                <img src={r.waveform_url} alt="Waveform" className="w-full" />
              </div>
            )}
            {r.spectrogram_url && (
              <div className="lab-panel p-4 space-y-2">
                <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">STFT Spectrogram</div>
                <img src={r.spectrogram_url} alt="Spectrogram" className="w-full" />
              </div>
            )}
          </div>

          {segChart.length > 0 && (
            <div className="lab-panel p-5 space-y-3">
              <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">Segment-Level Uncalibrated Spoof Score (4s Windows)</div>
              <div className="h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={segChart} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="2 3" stroke="#2A2723" vertical={false} />
                    <XAxis dataKey="window" tick={{ fill: '#9E978C', fontSize: 10 }} axisLine={{ stroke: '#2A2723' }} tickLine={false} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#70695F', fontSize: 10 }} axisLine={false} tickLine={false} />
                    <Tooltip contentStyle={{ background: '#171512', border: '1px solid #3C3731', borderRadius: 2, fontSize: 11.5 }} />
                    <ReferenceLine y={65} stroke="#B84F4F" strokeDasharray="4 4" />
                    <Bar dataKey="score" name="Synthetic %" radius={[1, 1, 0, 0]} maxBarSize={36}>
                      {segChart.map((d, idx) => (
                        <Cell key={idx} fill={d.suspicious ? '#B84F4F' : '#6F9E7E'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
