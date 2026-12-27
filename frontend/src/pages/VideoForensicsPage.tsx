import React, { useRef } from 'react';
import { Download, Film, Loader2, ScanLine, Trash2, UploadCloud } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ForensicStructurePanel } from '../components/ForensicStructurePanel';
import { InlineAlert, SectionHeader } from '../components/ShellComponents';
import { useVideoForensics } from '../context/VideoForensicsContext';
import { api } from '../services/api';

export function VideoForensicsPage({
  v2LazyEnabled = true,
  onnxSubprocessEnabled = false,
}: {
  v2LazyEnabled?: boolean;
  onnxSubprocessEnabled?: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const {
    file,
    previewUrl,
    maxFrames,
    busy,
    error,
    result,
    setMaxFrames,
    setError,
    stageFile,
    clearVideo,
    runVideo: runVideoAnalysis,
  } = useVideoForensics();

  const runVideo = () => {
    const effective = !v2LazyEnabled && onnxSubprocessEnabled ? Math.min(maxFrames, 6) : maxFrames;
    void runVideoAnalysis(effective);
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
  const vm = r.video_metadata || {};
  const tc = r.temporal_consistency || {};
  const frames: any[] = r.frames || [];
  const susp: any[] = r.suspicious_frames || [];
  const chartData = frames
    .filter((f) => f.deepfake_score !== null && f.deepfake_score !== undefined)
    .map((f) => ({
      ts: `${f.timestamp_sec}s`,
      score: +(f.deepfake_score * 100).toFixed(1),
      suspicious: f.suspicious,
    }));

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Multimodal V2 · Temporal & 3D Spatiotemporal Analysis"
        title="Video Forensics"
        subtitle="Samples representative frames, detects faces via OpenCV YuNet ONNX (MIT), scores frames with ViT deepfake detection (Apache-2.0), runs 3D spatiotemporal VideoMAE-Base (MIT, FF++) when enabled, and evaluates inter-frame temporal consistency. Single isolated frames never trigger a deepfake ruling."
      />

      {!v2LazyEnabled && !onnxSubprocessEnabled && (
        <InlineAlert tone="warn">
          Pretrained video deepfake weights (spatial frame ViT and the separate, resource-intensive 3D VideoMAE spatiotemporal model) are currently unavailable in this runtime due to memory constraints. Video metadata, frame extraction, YuNet face detection, and temporal consistency heuristics still run live.
        </InlineAlert>
      )}
      {!v2LazyEnabled && onnxSubprocessEnabled && (
        <InlineAlert tone="info">
          Running live multi-branch frame forensics: <strong>dima806 FP32 ONNX</strong> (face deepfake, isolated subprocess) + <strong>CommFor-384</strong> (general-scene synthetic, zero extra RAM) + optional <strong>ResNet50-T2V</strong> when bundled. 3D spatiotemporal VideoMAE remains disabled in this 1 GB runtime.
        </InlineAlert>
      )}

      <input
        ref={inputRef}
        type="file"
        accept=".mp4,.mov,.avi,.mkv,.webm"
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
          {file
            ? `Selected: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB · ${file.type || 'video/*'})`
            : 'Click to upload a video (MP4, MOV, AVI, MKV, WEBM · max 150 MB)'}
        </div>
        {file && (
          <div className="mt-1.5 text-[11px] font-mono text-[#8E877D]">
            Staged in memory across tab switches — click to replace
          </div>
        )}
      </div>

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      {previewUrl && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-[#2A2723] border border-[#2A2723]">
          <div className="lg:col-span-7 bg-[#0A0908] p-4 flex items-center justify-center">
            <video src={previewUrl} controls className="max-h-[340px] w-full" />
          </div>
          <div className="lg:col-span-5 bg-[#171512] p-5 flex flex-col justify-between gap-4">
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#C96A3A] inline-flex items-center gap-1.5">
                  <Film className="w-3.5 h-3.5" /> Sampling Configuration
                </div>
                <button
                  type="button"
                  onClick={clearVideo}
                  disabled={busy}
                  className="text-[10px] font-mono uppercase tracking-[0.12em] text-[#9E978C] hover:text-[#E09393] inline-flex items-center gap-1 disabled:opacity-40 transition"
                >
                  <Trash2 className="w-3 h-3" /> Clear
                </button>
              </div>
              <label className="block space-y-2 text-xs text-[#C8C0B5]">
                <span className="font-mono text-[11px]">
                  Sampled Frames: {!v2LazyEnabled && onnxSubprocessEnabled ? Math.min(maxFrames, 6) : maxFrames}
                  {!v2LazyEnabled && onnxSubprocessEnabled && maxFrames > 6 ? ' (capped at 6 in 1 GB ONNX mode)' : ''}
                </span>
                <input type="range" min={4} max={!v2LazyEnabled && onnxSubprocessEnabled ? 6 : 16} value={!v2LazyEnabled && onnxSubprocessEnabled ? Math.min(maxFrames, 6) : maxFrames} onChange={(e) => setMaxFrames(+e.target.value)} className="w-full lab-range" />
              </label>
              <p className="text-[11px] text-[#8E877D] leading-relaxed">
                Uses frame-level spatial classification (<code className="font-mono">dima806/deepfake_vs_real_image_detection</code>) + temporal consistency heuristics. Not an end-to-end 3D VideoMAE model.
              </p>
            </div>
            <button
              onClick={runVideo}
              disabled={busy}
              className="w-full py-3 bg-[#C96A3A] hover:bg-[#D87A4A] text-[#11100E] font-mono text-xs font-semibold uppercase tracking-[0.14em] inline-flex items-center justify-center gap-2 disabled:opacity-50 transition"
            >
              {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <ScanLine className="w-4 h-4" />}
              {busy ? 'Analyzing Frames & Temporal Signals…' : 'Analyze Video'}
            </button>
          </div>
        </div>
      )}

      {result && (
        <div className="space-y-6">
          <div className={`${(result.final_verdict || '').includes('DEEPFAKE') || (result.final_verdict || '').includes('SYNTHETIC') ? 'verdict-panel-ai' : 'verdict-panel-inconclusive'} p-6 flex flex-wrap items-start justify-between gap-4`}>
            <div className="space-y-1.5 max-w-3xl">
              <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                Video Assessment · {result.id} · AUTHENTICITY: {r.authenticity_status || 'NOT ESTABLISHED'}
              </div>
              <h2 className={`font-editorial text-4xl leading-none ${(result.final_verdict || '').includes('SYNTHETIC') || (result.final_verdict || '').includes('DEEPFAKE') ? 'text-[#E09393]' : 'text-[#E0BC7A]'}`}>
                {result.final_verdict}
              </h2>
              <p className="text-[13px] text-[#D7D1C8] leading-relaxed pt-1">{result.summary}</p>
            </div>
            <button onClick={exportPdf} className="px-4 py-2 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A] text-xs font-mono text-[#F2EFE9] inline-flex items-center gap-1.5">
              <Download className="w-3.5 h-3.5 text-[#C96A3A]" /> PDF Report
            </button>
          </div>

          <ForensicStructurePanel structure={r.forensic_structure} verdict={result.final_verdict} />

          {r.branch_scores && (
            <div className="lab-panel overflow-hidden">
              <div className="px-5 py-3 bg-[#13110F] border-b border-[#2A2723] text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">
                Independent Specialist Branches (Uncalibrated · Kept Separate)
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-px bg-[#2A2723]">
                {Object.entries(r.branch_scores).map(([key, b]: [string, any]) => (
                  <div key={key} className="bg-[#171512] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-medium text-[#F2EFE9]">{b.label}</span>
                      <span
                        className={`text-[9px] font-mono uppercase px-1.5 py-0.5 border ${
                          b.triggered
                            ? 'border-[#B84F4F]/60 text-[#E09393] bg-[#B84F4F]/10'
                            : b.status === 'completed'
                              ? 'border-[#3C3731] text-[#A39B90]'
                              : 'border-[#3C3731] text-[#70695F]'
                        }`}
                      >
                        {b.triggered ? 'TRIGGERED' : b.status === 'completed' ? 'OK' : 'OFFLINE'}
                      </span>
                    </div>
                    <div className={`font-mono text-2xl font-semibold ${b.triggered ? 'text-[#E09393]' : 'text-[#F2EFE9]'}`}>
                      {typeof b.agg_score === 'number' ? `${(b.agg_score * 100).toFixed(1)}%` : 'N/A'}
                    </div>
                    <div className="font-mono text-[10px] text-[#8E877D]">
                      {b.status === 'completed'
                        ? `Flagged ${b.flagged_frames}/${b.frames_scored} frames ≥ 65% · thr ${(b.threshold * 100).toFixed(0)}%`
                        : b.status}
                    </div>
                    <div className="text-[10.5px] text-[#7E776D] leading-snug">{b.role}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-px bg-[#2A2723] border border-[#2A2723] font-mono text-xs">
            {[
              ['Resolution', `${vm.width || '—'}×${vm.height || '—'}`],
              ['Duration', vm.duration_seconds !== undefined ? `${vm.duration_seconds}s` : '—'],
              ['Face Det.', r.face_detector || '—'],
              ['Frame Score (uncal.)', result.primary_score !== null ? `${(result.primary_score * 100).toFixed(1)}%` : 'N/A'],
              ['Hist. Corr.', tc.mean_histogram_correlation ?? '—'],
              ['Susp. Frames', result.status === 'completed' ? `${susp.length}/${frames.length}` : 'N/A (unavailable)'],
            ].map(([k, v]) => (
              <div key={k as string} className="bg-[#171512] p-3.5">
                <div className="text-[9px] uppercase tracking-[0.12em] text-[#7E776D]">{k}</div>
                <div className="text-sm font-semibold text-[#F2EFE9] mt-1 truncate">{v}</div>
              </div>
            ))}
          </div>

          <div className="bg-[#151310] border border-[#2A2723] px-4 py-2.5 text-[11px] text-[#A39B90]">
            Interpretation note: Zero suspicious frames does <strong className="text-[#F2EFE9]">not</strong> prove a video is authentic — non-face scenes, subtle edits, unseen generators, or unavailable models can all yield zero flagged frames. Conversely, in our 76-clip FakeParts benchmark, the 3-branch ensemble had an observed <strong className="text-[#E0BC7A]">12.5% real-video false-positive rate (2/16 YouTube-derived clips)</strong>; benchmark accuracy is <strong className="text-[#F2EFE9]">not</strong> universal accuracy.
          </div>

          {r.spatiotemporal_videomae && r.spatiotemporal_videomae.status === 'completed' && (
            <div className="lab-panel p-5 flex flex-wrap items-center justify-between gap-4 border-l-[3px] border-l-[#C96A3A]">
              <div className="space-y-1">
                <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#C96A3A]">
                  3D Spatiotemporal Transformer · VideoMAE-Base (MIT, FF++)
                </div>
                <div className="text-xs text-[#D7D1C8]">
                  Evaluated {r.spatiotemporal_videomae.frames_used} frames jointly using 3D tubelet attention (separate from frame-level ViT score).
                </div>
              </div>
              <div className="text-right font-mono">
                <div className={`text-xl font-semibold ${r.spatiotemporal_videomae.predicted_label === 'fake' ? 'text-[#E09393]' : 'text-[#9CC7A8]'}`}>
                  {(r.spatiotemporal_videomae.fake_probability * 100).toFixed(1)}% fake
                </div>
                <div className="text-[10px] text-[#7E776D]">
                  {r.spatiotemporal_videomae.inference_ms} ms · {r.spatiotemporal_videomae.predicted_label?.toUpperCase()}
                </div>
              </div>
            </div>
          )}

          {chartData.length > 0 && (
            <div className="lab-panel p-5 space-y-3">
              <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">Frame-by-Frame Deepfake Timeline</div>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="2 3" stroke="#2A2723" vertical={false} />
                    <XAxis dataKey="ts" tick={{ fill: '#9E978C', fontSize: 10 }} axisLine={{ stroke: '#2A2723' }} tickLine={false} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#70695F', fontSize: 10 }} axisLine={false} tickLine={false} />
                    <Tooltip contentStyle={{ background: '#171512', border: '1px solid #3C3731', borderRadius: 2, fontSize: 11.5 }} />
                    <ReferenceLine y={65} stroke="#B84F4F" strokeDasharray="4 4" />
                    <Bar dataKey="score" name="Deepfake %" radius={[1, 1, 0, 0]} maxBarSize={32}>
                      {chartData.map((d, idx) => (
                        <Cell key={idx} fill={d.suspicious ? '#B84F4F' : '#6F9E7E'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {Array.isArray(r.suspicious_timeline) && r.suspicious_timeline.length > 0 && (
            <div className="lab-panel overflow-hidden">
              <div className="px-5 py-3 bg-[#13110F] border-b border-[#2A2723] text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">
                Suspicious Timestamp &amp; Transition Timeline ({r.suspicious_timeline.length})
              </div>
              <div className="divide-y divide-[#23201C] text-[11px] font-mono">
                {r.suspicious_timeline.map((ev: any, idx: number) => (
                  <div key={idx} className="px-5 py-2.5 flex flex-wrap justify-between gap-2">
                    <span className="text-[#F2EFE9]">{ev.timestamp_sec}s · Frame #{ev.frame_index}</span>
                    <span className={ev.event === 'elevated_deepfake_score' ? 'text-[#E09393]' : 'text-[#E0BC7A]'}>
                      {ev.event.replace(/_/g, ' ')}
                    </span>
                    <span className="text-[#A39B90]">
                      {ev.score !== null && ev.score !== undefined ? `${(ev.score * 100).toFixed(1)}%` : '—'} · {ev.target}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Extracted Frame Gallery */}
          <div className="space-y-2.5">
            <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">Extracted Frame Evidence ({frames.length})</div>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
              {frames.map((fr) => (
                <div key={fr.frame_index} className={`bg-[#171512] border ${fr.suspicious ? 'border-[#B84F4F]/60' : 'border-[#2A2723]'} overflow-hidden`}>
                  {fr.thumbnail_url && <img src={fr.thumbnail_url} alt={`Frame ${fr.frame_index}`} className="w-full aspect-video object-cover bg-[#0A0908]" />}
                  <div className="p-2.5 font-mono text-[10px] space-y-0.5">
                    <div className="flex justify-between text-[#F2EFE9]">
                      <span>#{fr.frame_index} · {fr.timestamp_sec}s</span>
                      <span className={fr.suspicious ? 'text-[#E09393]' : 'text-[#9CC7A8]'}>
                        {fr.deepfake_score !== null ? `${(fr.deepfake_score * 100).toFixed(0)}%` : 'N/A'}
                      </span>
                    </div>
                    <div className="text-[#70695F]">{fr.analysis_target}</div>
                    {(typeof fr.commfor_score === 'number' || typeof fr.t2v_score === 'number') && (
                      <div className="flex flex-wrap gap-x-2 text-[9px] text-[#8E877D]">
                        {typeof fr.commfor_score === 'number' && <span>CF {(fr.commfor_score * 100).toFixed(0)}%</span>}
                        {typeof fr.t2v_score === 'number' && <span>T2V {(fr.t2v_score * 100).toFixed(0)}%</span>}
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
