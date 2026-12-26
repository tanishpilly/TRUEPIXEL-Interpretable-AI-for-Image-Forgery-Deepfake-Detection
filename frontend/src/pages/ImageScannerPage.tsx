import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Eye,
  FileImage,
  FlaskConical,
  Loader2,
  RefreshCw,
  RotateCcw,
  ScanLine,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { IndicatorPill, InlineAlert, SectionHeader } from '../components/ShellComponents';
import { api } from '../services/api';
import type { DemoSample, Investigation, PageId } from '../types/forensics';

const PIPELINE_STAGES = [
  { key: 'ingest', label: 'IMAGE INGESTION', detail: 'Validating magic bytes, EXIF orientation & SHA-256 fingerprint' },
  { key: 'pixel', label: 'PIXEL ANALYSIS', detail: 'Noise residuals, ELA, edge coherence & ORB copy-move checks' },
  { key: 'ai', label: 'AI DETECTION', detail: 'Running CommFor-384 (or CIFAKE 32×32 for tiny inputs)' },
  { key: 'crosscheck', label: 'FORENSIC CROSS-CHECK', detail: 'Independent CASIA V2 manipulation & splicing inspection' },
  { key: 'verdict', label: 'GENERATING VERDICT', detail: 'Evidence Fusion, calibration band & uncertainty synthesis' },
] as const;

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatRatio(w: number, h: number): string {
  if (!w || !h) return '—';
  const r = Math.max(w, h) / Math.min(w, h);
  const orient = w === h ? 'Square' : w > h ? 'Landscape' : 'Portrait';
  return `${r.toFixed(2)}:1 ${orient}`;
}

function domainBadge(dom: string) {
  if (dom === 'in_domain') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 rounded-full bg-emerald-500/12 text-emerald-300 border border-emerald-500/35">IN DOMAIN</span>;
  }
  if (dom === 'caution_upscaled') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 rounded-full bg-amber-500/12 text-amber-300 border border-amber-500/35">UPSCALE CAUTION</span>;
  }
  if (dom === 'in_domain_center_crop_note') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 rounded-full bg-cyan-500/12 text-cyan-200 border border-cyan-500/35">CENTER CROP</span>;
  }
  if (dom === 'aspect_ratio_shift') {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 rounded-full bg-amber-500/12 text-amber-300 border border-amber-500/35">ASPECT SHIFT</span>;
  }
  if (dom.startsWith('out_of_domain')) {
    return <span className="font-mono text-[9.5px] px-2 py-0.5 rounded-full bg-slate-800/90 text-amber-200 border border-amber-500/40">OUT OF DOMAIN</span>;
  }
  return <span className="font-mono text-[9.5px] px-2 py-0.5 rounded-full bg-slate-800/90 text-slate-400 border border-slate-700">UNAVAILABLE</span>;
}

function normalizeVerdictKind(verdict: string): 'real' | 'ai' | 'inconclusive' {
  const v = (verdict || '').toLowerCase();
  if (v.includes('ai-generated')) return 'ai';
  if (v.includes('real image') || v.includes('authentic')) return 'real';
  return 'inconclusive';
}

export function ImageScannerPage({
  samples,
  activeInvestigation,
  onInvestigated,
  onNavigate,
}: {
  samples: DemoSample[];
  activeInvestigation: Investigation | null;
  onInvestigated: (inv: Investigation | null) => void;
  onNavigate: (p: PageId) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const scanTokenRef = useRef(0);
  const resultAnchorRef = useRef<HTMLDivElement>(null);

  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewDims, setPreviewDims] = useState<{ w: number; h: number } | null>(null);
  const [previewSample, setPreviewSample] = useState<DemoSample | null>(null);

  const [localResult, setLocalResult] = useState<Investigation | null>(null);
  const [scanning, setScanning] = useState(false);
  const [activeStage, setActiveStage] = useState<number>(-1);
  const [error, setError] = useState<string | null>(null);
  const [copiedHash, setCopiedHash] = useState(false);

  // Sync when a saved case is opened from History (no staged local file)
  useEffect(() => {
    if (activeInvestigation && !selectedFile && !previewSample && !scanning) {
      setLocalResult(activeInvestigation);
    }
  }, [activeInvestigation, selectedFile, previewSample, scanning]);

  // Clean up object URL on unmount or file change
  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  // Honest stage pacing while single HTTP request is in flight (never marks final Verdict complete until response arrives!)
  useEffect(() => {
    if (!scanning) return;
    setActiveStage(0);
    const timers = [
      window.setTimeout(() => setActiveStage((s) => (s < 1 ? 1 : s)), 380),
      window.setTimeout(() => setActiveStage((s) => (s < 2 ? 2 : s)), 1100),
      window.setTimeout(() => setActiveStage((s) => (s < 3 ? 3 : s)), 2100),
    ];
    return () => timers.forEach((t) => window.clearTimeout(t));
  }, [scanning]);

  const stageFile = (file: File) => {
    // Invalidate any in-flight scan result from a prior image immediately
    scanTokenRef.current += 1;
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    const objUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewSample(null);
    setPreviewUrl(objUrl);
    setPreviewDims(null);
    setLocalResult(null);
    onInvestigated(null);
    setError(null);
    setScanning(false);
    setActiveStage(-1);
    setCopiedHash(false);

    // Measure actual pixel dimensions client-side (if decodable)
    const probe = new Image();
    probe.onload = () => setPreviewDims({ w: probe.naturalWidth, h: probe.naturalHeight });
    probe.onerror = () => setPreviewDims(null);
    probe.src = objUrl;
  };

  const resetAll = () => {
    scanTokenRef.current += 1;
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewSample(null);
    setPreviewUrl(null);
    setPreviewDims(null);
    setLocalResult(null);
    onInvestigated(null);
    setError(null);
    setScanning(false);
    setActiveStage(-1);
    setCopiedHash(false);
  };

  const runScan = async () => {
    if (scanning) return;
    if (!selectedFile && !previewSample) return;

    const myToken = ++scanTokenRef.current;
    setError(null);
    setLocalResult(null);
    setScanning(true);
    setActiveStage(0);

    try {
      const inv = selectedFile
        ? await api.analyzeImage(selectedFile)
        : await api.analyzeSample(previewSample!.id);

      if (myToken !== scanTokenRef.current) return; // Superseded by newer upload
      setActiveStage(4);
      setLocalResult(inv);
      onInvestigated(inv);
      if (!previewDims && inv.width && inv.height) {
        setPreviewDims({ w: inv.width, h: inv.height });
      }
      window.setTimeout(() => {
        resultAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }, 120);
    } catch (e: any) {
      if (myToken !== scanTokenRef.current) return;
      setError(e?.message || 'Image scan failed. Verify the file is a valid image (JPEG, PNG, TIFF, BMP, WEBP ≤ 15 MB) and the backend is running.');
      setActiveStage(-1);
    } finally {
      if (myToken === scanTokenRef.current) {
        setScanning(false);
      }
    }
  };

  const handleSampleClick = async (s: DemoSample) => {
    if (scanning) return;
    const myToken = ++scanTokenRef.current;
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewSample(s);
    setPreviewUrl(s.image_url);
    setPreviewDims(null);
    setLocalResult(null);
    onInvestigated(null);
    setError(null);
    setCopiedHash(false);
    setScanning(true);
    setActiveStage(0);

    try {
      const inv = await api.analyzeSample(s.id);
      if (myToken !== scanTokenRef.current) return;
      setActiveStage(4);
      setLocalResult(inv);
      onInvestigated(inv);
      setPreviewDims({ w: inv.width, h: inv.height });
      window.setTimeout(() => {
        resultAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }, 120);
    } catch (e: any) {
      if (myToken !== scanTokenRef.current) return;
      setError(e?.message || 'Failed to analyze demo sample.');
      setActiveStage(-1);
    } finally {
      if (myToken === scanTokenRef.current) {
        setScanning(false);
      }
    }
  };

  const displayedPreviewUrl = previewUrl || localResult?.image_url || null;
  const displayedFilename = selectedFile?.name || previewSample?.filename || localResult?.filename || '';
  const displayedSizeBytes = selectedFile?.size || localResult?.file_size_bytes || 0;
  const displayedWidth = previewDims?.w || localResult?.width || 0;
  const displayedHeight = previewDims?.h || localResult?.height || 0;
  const displayedFormat =
    (localResult?.image_format || selectedFile?.type?.replace('image/', '').toUpperCase() || displayedFilename.split('.').pop()?.toUpperCase() || 'IMAGE');
  const hasStaged = Boolean(displayedPreviewUrl);
  const canScan = Boolean(selectedFile || previewSample) && !scanning;

  const copySha = (sha: string) => {
    navigator.clipboard?.writeText(sha).then(() => {
      setCopiedHash(true);
      window.setTimeout(() => setCopiedHash(false), 1800);
    }).catch(() => {});
  };

  // Extract real backend fields cleanly
  const renderResultPanel = (inv: Investigation) => {
    const verdictKind = normalizeVerdictKind(inv.final_verdict);
    const commfor = inv.detectors.find((d) => d.detector_name === 'commfor_ai_detector');
    const aigen = inv.detectors.find((d) => d.detector_name === 'ai_generated_detector');
    const forg = inv.detectors.find((d) => d.detector_name === 'forgery_detector');
    const sb = inv.fusion?.score_breakdown || {};
    const mf = inv.fusion?.manipulation_finding;

    const maxDim = Math.max(inv.width || 0, inv.height || 0);
    const minDim = Math.min(inv.width || 0, inv.height || 0);
    const primaryIsCommfor = sb.primary_ai_detector
      ? sb.primary_ai_detector === 'commfor_ai_detector'
      : maxDim > 64 && Boolean(commfor);
    const primaryDet = primaryIsCommfor ? commfor : aigen;

    const pDom = primaryIsCommfor
      ? (sb.commfor_domain_status || (minDim < 128 ? 'out_of_domain_upscaled' : minDim < 384 ? 'caution_upscaled' : 'in_domain'))
      : (sb.cifake_domain_status || (maxDim > 64 ? 'out_of_domain_downscaled' : 'in_domain'));
    const casiaDom = sb.casia_domain_status || (maxDim <= 64 ? 'out_of_domain_upscaled' : 'in_domain');

    const pProbs = (primaryDet?.probabilities || {}) as Record<string, number>;
    const pCal = primaryDet?.score;
    const pRaw = pProbs.raw_ai_generated;
    const pPct = pCal !== null && pCal !== undefined ? Math.max(0, Math.min(100, pCal * 100)) : null;

    const fProbs = (forg?.probabilities || {}) as Record<string, number>;
    const fCal = forg?.score;
    const fRaw = fProbs.raw_tampered;
    const fPct = fCal !== null && fCal !== undefined ? Math.max(0, Math.min(100, fCal * 100)) : null;
    const manipStatus = (mf?.status || (fCal !== null && fCal !== undefined ? (fCal >= 0.65 ? 'tampered' : fCal <= 0.35 ? 'authentic' : 'borderline') : 'unavailable')).toLowerCase();

    const copyMoveTest = inv.forensics.find((t) => t.test_name === 'copy_move');
    const noiseTest = inv.forensics.find((t) => t.test_name === 'noise');
    const elaTest = inv.forensics.find((t) => t.test_name === 'compression_ela');
    const edgeTest = inv.forensics.find((t) => t.test_name === 'edge');
    const metaTest = inv.forensics.find((t) => t.test_name === 'metadata');

    const uncertaintyFlags = inv.uncertainty?.flags || [];
    const domainWarnings = uncertaintyFlags.filter((u) =>
      ['commfor_upscale_caution', 'commfor_center_crop_note', 'jpeg_recall_caveat', 'cifake_resolution_mismatch', 'low_resolution', 'casia_aspect_ratio_shift', 'lossless_ela_caveat'].includes(u.code)
    );

    const heroCfg =
      verdictKind === 'real'
        ? {
            panelClass: 'verdict-panel-real',
            iconWrap: 'bg-emerald-500/15 border-emerald-400/40 text-emerald-300',
            textClass: 'text-emerald-300',
            eyebrow: 'VERIFIED CLASSIFICATION',
            Icon: ShieldCheck,
          }
        : verdictKind === 'ai'
          ? {
              panelClass: 'verdict-panel-ai',
              iconWrap: 'bg-rose-500/15 border-rose-400/45 text-rose-300',
              textClass: 'text-rose-300',
              eyebrow: 'SYNTHETIC ORIGIN DETECTED',
              Icon: Bot,
            }
          : {
              panelClass: 'verdict-panel-inconclusive',
              iconWrap: 'bg-amber-500/15 border-amber-400/40 text-amber-300',
              textClass: 'text-amber-300',
              eyebrow: 'UNCERTAIN / ABSTAINED',
              Icon: AlertTriangle,
            };

    const HeroIcon = heroCfg.Icon;
    const barColor =
      verdictKind === 'real'
        ? 'from-emerald-500 to-emerald-400'
        : verdictKind === 'ai'
          ? 'from-rose-600 to-rose-400'
          : 'from-amber-500 to-amber-400';

    const manipTone =
      manipStatus === 'tampered'
        ? 'bg-rose-500/15 text-rose-300 border-rose-500/40'
        : manipStatus === 'authentic'
          ? 'bg-emerald-500/12 text-emerald-300 border-emerald-500/35'
          : manipStatus === 'borderline'
            ? 'bg-amber-500/12 text-amber-300 border-amber-500/35'
            : 'bg-slate-800/80 text-slate-400 border-slate-700';

    const manipLabel =
      manipStatus === 'tampered'
        ? 'POSSIBLE MANIPULATION'
        : manipStatus === 'authentic'
          ? 'AUTHENTIC / UNEDITED'
          : manipStatus === 'borderline'
            ? 'BORDERLINE'
            : manipStatus === 'out_of_domain'
              ? 'OUT OF DOMAIN'
              : 'UNAVAILABLE';

    return (
      <motion.div
        ref={resultAnchorRef}
        key={inv.id}
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -10 }}
        transition={{ duration: 0.32, ease: [0.22, 1, 0.36, 1] }}
        className="space-y-5"
      >
        {/* 1. HERO VERDICT PANEL */}
        <div className={`${heroCfg.panelClass} rounded-2xl p-6 lg:p-7 relative overflow-hidden`}>
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-5">
            <div className="flex items-start gap-4 min-w-0">
              <div className={`w-14 h-14 rounded-2xl border flex items-center justify-center shrink-0 ${heroCfg.iconWrap}`}>
                <HeroIcon className="w-7 h-7" />
              </div>
              <div className="min-w-0 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono tracking-[0.2em] text-slate-400">
                  <span>{heroCfg.eyebrow}</span>
                  <span className="text-slate-600">•</span>
                  <span className="text-cyan-400">{inv.id}</span>
                </div>
                <h2 className={`text-3xl sm:text-4xl font-extrabold tracking-tight leading-none ${heroCfg.textClass}`}>
                  {inv.final_verdict}
                </h2>
                <p className="text-sm text-slate-200/90 leading-relaxed max-w-3xl pt-1">
                  {inv.verdict_summary}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap lg:flex-col items-center lg:items-end gap-2 shrink-0">
              {canScan && (
                <button
                  onClick={runScan}
                  className="px-3.5 py-2 rounded-lg bg-slate-900/90 border border-slate-700/80 hover:border-cyan-400/50 text-xs font-medium text-slate-200 inline-flex items-center gap-1.5 transition"
                >
                  <RefreshCw className="w-3.5 h-3.5 text-cyan-300" /> Scan Again
                </button>
              )}
              <button
                onClick={() => {
                  resetAll();
                  inputRef.current?.click();
                }}
                className="px-3.5 py-2 rounded-lg bg-cyan-500/12 border border-cyan-500/35 hover:bg-cyan-500/20 text-xs font-medium text-cyan-200 inline-flex items-center gap-1.5 transition"
              >
                <UploadCloud className="w-3.5 h-3.5" /> New Image
              </button>
            </div>
          </div>

          {/* Evidence telemetry bar */}
          <div className="mt-5 pt-4 border-t border-white/10 flex flex-wrap items-center gap-x-5 gap-y-2 text-[11px] font-mono text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5 text-emerald-400" />
              SHA-256: <span className="text-slate-200">{inv.sha256.slice(0, 16)}…{inv.sha256.slice(-6)}</span>
              <button
                onClick={() => copySha(inv.sha256)}
                className="ml-0.5 text-slate-500 hover:text-cyan-300 transition"
                title="Copy full SHA-256"
              >
                {copiedHash ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              </button>
            </span>
            <span>
              UNCERTAINTY:{' '}
              <strong className={inv.uncertainty?.level === 'high' ? 'text-rose-300' : inv.uncertainty?.level === 'moderate' ? 'text-amber-300' : 'text-emerald-300'}>
                {(inv.uncertainty?.level || 'UNKNOWN').toUpperCase()}
              </strong>
            </span>
            <span>
              SOURCE: <strong className="text-slate-200 uppercase">{inv.source_type}</strong>
            </span>
            {inv.sample_true_label && (
              <span>
                GROUND TRUTH: <strong className="text-cyan-300 uppercase">{inv.sample_true_label}</strong>
              </span>
            )}
          </div>
        </div>

        {/* 2. TWO CLEARLY SEPARATED FORENSIC SECTIONS */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* SECTION A: AI GENERATION ANALYSIS */}
          <div className="glass-panel rounded-2xl p-5 sm:p-6 space-y-4 border-violet-500/20 relative overflow-hidden">
            <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-violet-500/70 via-cyan-400/40 to-transparent" />
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="w-9 h-9 rounded-xl bg-violet-500/15 border border-violet-500/35 flex items-center justify-center shrink-0">
                  <Sparkles className="w-4 h-4 text-violet-300" />
                </div>
                <div>
                  <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-violet-300">SECTION A • ORIGIN</div>
                  <h3 className="text-base font-bold text-white">AI Generation Analysis</h3>
                </div>
              </div>
              {primaryDet?.status === 'completed' ? domainBadge(pDom) : domainBadge('unavailable')}
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl bg-slate-950/70 border border-slate-800/80 p-3">
                <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">AI Detector</div>
                <div className="font-semibold text-white mt-0.5 truncate">
                  {primaryIsCommfor ? 'OwensLab CommFor-384' : 'CIFAKE ResNet32'}
                </div>
                <div className="text-[10px] font-mono text-slate-400 mt-0.5">
                  {primaryIsCommfor ? 'ViT-S/16 @ 384×384 (CVPR 2025)' : 'Native 32×32 CNN'}
                </div>
              </div>
              <div className="rounded-xl bg-slate-950/70 border border-slate-800/80 p-3">
                <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">Model Version</div>
                <div className="font-mono text-[11px] text-cyan-300 mt-0.5 break-all leading-snug">
                  {primaryDet?.model_version || 'unavailable'}
                </div>
              </div>
            </div>

            {/* Scores & 3-zone calibration bar */}
            {primaryDet?.status === 'completed' && pPct !== null ? (
              <div className="space-y-3 rounded-xl bg-slate-950/60 border border-slate-800/75 p-4">
                <div className="flex flex-wrap items-end justify-between gap-2">
                  <div>
                    <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                      {primaryIsCommfor ? 'Calibrated AI Score (Val-Platt)' : 'Calibrated AI Score'}
                    </div>
                    <div className="text-3xl font-bold font-mono text-white tracking-tight mt-0.5">
                      {pPct.toFixed(1)}%
                      <span className="text-xs font-normal text-slate-400 ml-2">AI-generated</span>
                    </div>
                  </div>
                  {pRaw !== undefined && (
                    <div className="text-right">
                      <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">Raw Score</div>
                      <div className="text-sm font-mono font-semibold text-slate-300">
                        {(pRaw * 100).toFixed(1)}%
                      </div>
                    </div>
                  )}
                </div>

                {/* 3-zone threshold bar */}
                <div className="space-y-1.5">
                  <div className="relative h-2.5 rounded-full overflow-hidden bg-slate-900 border border-slate-800">
                    {/* Threshold zone dividers */}
                    <div className="absolute inset-y-0 left-[35%] w-px bg-slate-600/80 z-10" />
                    <div className="absolute inset-y-0 left-[65%] w-px bg-slate-600/80 z-10" />
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${pPct}%` }}
                      transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
                      className={`h-full rounded-full bg-gradient-to-r ${barColor}`}
                    />
                  </div>
                  <div className="flex justify-between text-[9.5px] font-mono text-slate-500">
                    <span className="text-emerald-400/80">0–35% Real</span>
                    <span className="text-amber-400/80">35–65% Inconclusive</span>
                    <span className="text-rose-400/80">65–100% AI-Gen</span>
                  </div>
                </div>
              </div>
            ) : (
              <InlineAlert tone="warn">
                {primaryDet?.explanation || 'Primary AI-generated detector is unavailable for this investigation.'}
              </InlineAlert>
            )}

            {/* Confidence / uncertainty explanation */}
            <div className="text-xs text-slate-300 leading-relaxed space-y-2">
              <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">Confidence &amp; Uncertainty Notes</div>
              <p className="text-slate-300/90">{primaryDet?.explanation || inv.verdict_summary}</p>
            </div>

            {/* Domain warnings */}
            {domainWarnings.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[10px] font-mono uppercase tracking-wider text-amber-300/90">Domain Warnings</div>
                <div className="space-y-1.5">
                  {domainWarnings.map((w, idx) => (
                    <div key={idx} className="rounded-lg bg-amber-500/8 border border-amber-500/25 px-3 py-2 text-[11px] text-amber-100/90 flex items-start gap-2">
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                      <span><strong className="text-amber-200">{w.title}:</strong> {w.detail}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Secondary CIFAKE 32x32 reference note when CommFor-384 is primary */}
            {primaryIsCommfor && aigen && (
              <div className="rounded-lg bg-slate-950/60 border border-slate-800 border-dashed px-3 py-2 text-[10.5px] font-mono flex flex-wrap items-center justify-between gap-2 text-slate-400">
                <span className="truncate">
                  Ref. CIFAKE 32×32: {aigen.status === 'completed' && aigen.score !== null ? `${(aigen.score * 100).toFixed(1)}% raw` : 'unavailable'}
                </span>
                <span className="text-amber-300/80">OUT OF DOMAIN (excluded)</span>
              </div>
            )}
          </div>

          {/* SECTION B: IMAGE MANIPULATION ANALYSIS (STRICTLY SEPARATE) */}
          <div className="glass-panel rounded-2xl p-5 sm:p-6 space-y-4 border-cyan-500/20 relative overflow-hidden">
            <div className="absolute inset-x-0 top-0 h-px bg-gradient-to-r from-cyan-400/70 via-violet-500/35 to-transparent" />
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="w-9 h-9 rounded-xl bg-cyan-500/12 border border-cyan-500/35 flex items-center justify-center shrink-0">
                  <ShieldAlert className="w-4 h-4 text-cyan-300" />
                </div>
                <div>
                  <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-cyan-300">SECTION B • SEPARATE TASK</div>
                  <h3 className="text-base font-bold text-white">Image Manipulation Analysis</h3>
                </div>
              </div>
              <span className={`font-mono text-[9.5px] px-2.5 py-0.5 rounded-full border ${manipTone}`}>
                {manipLabel}
              </span>
            </div>

            <div className="rounded-lg bg-cyan-500/8 border border-cyan-500/20 px-3 py-2 text-[11px] text-cyan-100/90 leading-snug">
              Independent of AI generation: a <strong className="text-emerald-300">REAL IMAGE</strong> can still show splicing, cloning, or post-hoc editing. Never combined into the AI verdict.
            </div>

            {/* CASIA V2 score panel */}
            <div className="rounded-xl bg-slate-950/60 border border-slate-800/75 p-4 space-y-3">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400">CASIA V2 Forgery Detector</div>
                  <div className="font-mono text-[10.5px] text-slate-500 mt-0.5 break-all">
                    {forg?.model_version || 'unavailable'}
                  </div>
                </div>
                {domainBadge(casiaDom)}
              </div>

              {forg?.status === 'completed' && fPct !== null ? (
                <>
                  <div className="flex flex-wrap items-end justify-between gap-2">
                    <div className="text-3xl font-bold font-mono text-white tracking-tight">
                      {fPct.toFixed(1)}%
                      <span className="text-xs font-normal text-slate-400 ml-2">tampered score</span>
                    </div>
                    {fRaw !== undefined && (
                      <div className="text-right">
                        <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">Raw Softmax</div>
                        <div className="text-sm font-mono font-semibold text-slate-300">
                          {(fRaw * 100).toFixed(1)}%
                        </div>
                      </div>
                    )}
                  </div>
                  <div className="relative h-2.5 rounded-full overflow-hidden bg-slate-900 border border-slate-800">
                    <div className="absolute inset-y-0 left-[35%] w-px bg-slate-600/80 z-10" />
                    <div className="absolute inset-y-0 left-[65%] w-px bg-slate-600/80 z-10" />
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${fPct}%` }}
                      transition={{ duration: 0.65, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
                      className={`h-full rounded-full ${
                        manipStatus === 'tampered'
                          ? 'bg-gradient-to-r from-rose-600 to-rose-400'
                          : manipStatus === 'authentic'
                            ? 'bg-gradient-to-r from-emerald-500 to-cyan-400'
                            : 'bg-gradient-to-r from-amber-500 to-amber-400'
                      }`}
                    />
                  </div>
                  <div className="text-[11px] text-slate-300/90 leading-relaxed">
                    {mf?.summary || forg.explanation}
                  </div>
                </>
              ) : (
                <div className="text-xs text-slate-400">
                  {forg?.explanation || 'CASIA V2 manipulation detector is unavailable.'}
                </div>
              )}
            </div>

            {/* PixelDNA Splicing / Copy-Move / Signal Findings */}
            <div className="space-y-2">
              <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">
                PixelDNA Signal &amp; Copy-Move Indicators (Heuristic)
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {[
                  { title: 'ORB Copy-Move', t: copyMoveTest },
                  { title: 'Noise Consistency', t: noiseTest },
                  { title: 'Compression (ELA)', t: elaTest },
                  { title: 'Edge Coherence', t: edgeTest },
                ].map(({ title, t }) => (
                  <div key={title} className="rounded-lg bg-slate-950/70 border border-slate-800/80 p-2.5 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-medium text-slate-200">{title}</span>
                      <IndicatorPill level={t?.indicator_level || 'unavailable'} />
                    </div>
                    <div className="text-[10px] text-slate-400 line-clamp-2 leading-snug">
                      {t?.summary || 'Not available for this image.'}
                    </div>
                  </div>
                ))}
              </div>
              {metaTest && (
                <div className="rounded-lg bg-slate-950/70 border border-slate-800/80 px-3 py-2 flex items-center justify-between gap-3 text-[10.5px]">
                  <span className="text-slate-400 truncate">
                    <strong className="text-slate-300">Metadata:</strong> {metaTest.summary}
                  </span>
                  <IndicatorPill level={metaTest.indicator_level} />
                </div>
              )}
            </div>
          </div>
        </div>

        {/* 3. OPTIONAL DEEP-DIVE NAVIGATION STRIP */}
        <div className="glass-panel rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-slate-400 flex items-center gap-2">
            <Eye className="w-4 h-4 text-cyan-400 shrink-0" />
            <span>Want to inspect evidence heatmaps, challenge stability, or export a dossier?</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {[
              { id: 'xray' as PageId, label: 'Forensic X-Ray' },
              { id: 'pixeldna' as PageId, label: 'PixelDNA (6 Tests)' },
              { id: 'crossexam' as PageId, label: 'Cross-Examination' },
              { id: 'graph' as PageId, label: 'Evidence Graph' },
              { id: 'counterfactual' as PageId, label: 'Counterfactual' },
              { id: 'reports' as PageId, label: 'PDF Report' },
            ].map((b) => (
              <button
                key={b.id}
                onClick={() => onNavigate(b.id)}
                className="px-3 py-1.5 rounded-lg bg-slate-900/90 border border-slate-700/80 hover:border-cyan-400/50 text-[11px] font-medium text-slate-200 hover:text-white inline-flex items-center gap-1 transition"
              >
                {b.label} <ArrowRight className="w-3 h-3 text-cyan-400" />
              </button>
            ))}
          </div>
        </div>
      </motion.div>
    );
  };

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="FORENSIC INGESTION WORKSTATION"
        title="Image Scanner"
        subtitle="Upload an image to preview it, inspect its metadata, and run multi-stage digital forensics with the verdict rendered immediately below — no page switching required."
        action={
          hasStaged ? (
            <button
              onClick={resetAll}
              disabled={scanning}
              className="px-3.5 py-2 rounded-lg glass-panel text-xs text-slate-300 hover:text-white hover:border-cyan-500/40 inline-flex items-center gap-1.5 transition disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Clear Workspace
            </button>
          ) : undefined
        }
      />

      {/* Hidden shared file input */}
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

      {/* Upload Dropzone (full hero when empty, compact bar when staged) */}
      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) stageFile(f);
        }}
        onClick={() => !scanning && inputRef.current?.click()}
        className={`rounded-2xl border-2 border-dashed transition-all cursor-pointer ${
          dragOver
            ? 'border-cyan-400 bg-cyan-500/10 shadow-[0_0_32px_rgba(34,211,238,0.16)]'
            : hasStaged
              ? 'border-slate-700/70 bg-slate-950/50 hover:border-cyan-400/50 px-5 py-3.5'
              : 'glass-panel-glow border-cyan-500/35 hover:border-cyan-400/70 px-8 py-12 text-center'
        } ${scanning ? 'pointer-events-none opacity-60' : ''}`}
      >
        {hasStaged ? (
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2.5 text-slate-300">
              <UploadCloud className="w-4 h-4 text-cyan-400 shrink-0" />
              <span>Drop another image here or click to replace the current evidence file</span>
            </div>
            <span className="font-mono text-[10px] text-slate-500">JPEG · PNG · TIFF · BMP · WEBP (≤ 15 MB)</span>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3.5">
            <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-cyan-500/15 to-violet-600/15 border border-cyan-400/35 flex items-center justify-center shadow-[0_0_24px_rgba(34,211,238,0.12)]">
              <UploadCloud className="w-8 h-8 text-cyan-300" />
            </div>
            <div>
              <div className="text-lg font-semibold text-white">Drop evidence image or click to browse</div>
              <div className="text-xs text-slate-400 mt-1">
                Validated by magic bytes &amp; Pillow decode • Original bytes preserved unmodified • Max 15 MB
              </div>
            </div>
            <div className="flex flex-wrap justify-center gap-2 pt-1 text-[10px] font-mono text-slate-400">
              <span className="px-2.5 py-1 rounded-full bg-slate-900/90 border border-slate-800">SHA-256 Fingerprinted</span>
              <span className="px-2.5 py-1 rounded-full bg-slate-900/90 border border-slate-800">CommFor-384 AI Detection</span>
              <span className="px-2.5 py-1 rounded-full bg-slate-900/90 border border-slate-800">CASIA V2 Manipulation</span>
              <span className="px-2.5 py-1 rounded-full bg-slate-900/90 border border-slate-800">6 PixelDNA Checks</span>
            </div>
          </div>
        )}
      </div>

      {/* Error banner */}
      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      {/* STAGED IMAGE PREVIEW + SCAN ACTION + LIVE PROCESSING STAGES */}
      <AnimatePresence mode="wait">
        {hasStaged && (
          <motion.div
            key={displayedPreviewUrl}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.22 }}
            className="glass-panel-glow rounded-2xl p-5 sm:p-6"
          >
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Large Image Preview with Forensic Reticles & Live Scanning Beam */}
              <div className="lg:col-span-7">
                <div className="reticle-frame rounded-xl overflow-hidden bg-[#030508] border border-slate-800/90 relative flex items-center justify-center min-h-[280px] max-h-[500px]">
                  <img
                    src={displayedPreviewUrl!}
                    alt={displayedFilename || 'Uploaded evidence preview'}
                    className={`w-full max-h-[496px] object-contain transition duration-300 ${scanning ? 'brightness-[0.82] contrast-[1.06]' : ''}`}
                  />

                  {/* Corner reticle brackets */}
                  <div className="reticle-corner reticle-tl" />
                  <div className="reticle-corner reticle-tr" />
                  <div className="reticle-corner reticle-bl" />
                  <div className="reticle-corner reticle-br" />

                  {/* Live scanning overlay */}
                  {scanning && (
                    <>
                      <div className="absolute inset-0 scan-pixel-overlay pointer-events-none opacity-65" />
                      <div className="scan-beam">
                        <div className="scan-beam-trail" />
                      </div>
                      <div className="absolute top-3.5 right-3.5 px-2.5 py-1 rounded-full bg-black/80 border border-cyan-400/50 text-[10px] font-mono text-cyan-300 flex items-center gap-1.5 backdrop-blur-sm">
                        <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse-soft" />
                        SCANNING ACTIVE
                      </div>
                    </>
                  )}

                  {/* Top-left subtle file badge */}
                  <div className="absolute bottom-3 left-3 px-2.5 py-1 rounded-md bg-black/75 border border-white/10 text-[10px] font-mono text-slate-300 backdrop-blur-sm">
                    {displayedFormat} {displayedWidth > 0 && displayedHeight > 0 ? `• ${displayedWidth}×${displayedHeight} px` : ''}
                  </div>
                </div>
              </div>

              {/* Right Column: File Metadata + Prominent SCAN IMAGE Button + Processing Pipeline */}
              <div className="lg:col-span-5 flex flex-col gap-4">
                <div className="space-y-2.5">
                  <div className="flex items-center gap-2 text-[10px] font-mono uppercase tracking-[0.2em] text-cyan-400">
                    <FileImage className="w-3.5 h-3.5" />
                    EVIDENCE FILE DETAILS
                  </div>
                  <div className="text-lg font-bold text-white break-all leading-snug">
                    {displayedFilename || 'Evidence Image'}
                  </div>
                  <div className="grid grid-cols-2 gap-2.5 text-xs">
                    <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-3">
                      <div className="text-[10px] font-mono text-slate-500 uppercase">File Size</div>
                      <div className="font-mono font-semibold text-slate-100 mt-0.5">{formatBytes(displayedSizeBytes)}</div>
                    </div>
                    <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-3">
                      <div className="text-[10px] font-mono text-slate-500 uppercase">Dimensions</div>
                      <div className="font-mono font-semibold text-slate-100 mt-0.5">
                        {displayedWidth > 0 && displayedHeight > 0 ? `${displayedWidth} × ${displayedHeight}` : '—'}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-3">
                      <div className="text-[10px] font-mono text-slate-500 uppercase">Format</div>
                      <div className="font-mono font-semibold text-slate-100 mt-0.5 truncate">{displayedFormat}</div>
                    </div>
                    <div className="rounded-xl bg-slate-950/75 border border-slate-800/80 p-3">
                      <div className="text-[10px] font-mono text-slate-500 uppercase">Aspect Ratio</div>
                      <div className="font-mono font-semibold text-slate-100 mt-0.5 truncate">{formatRatio(displayedWidth, displayedHeight)}</div>
                    </div>
                  </div>
                </div>

                {/* Primary SCAN IMAGE CTA */}
                <div className="space-y-2">
                  <button
                    onClick={runScan}
                    disabled={!canScan}
                    className={`w-full py-3.5 px-5 rounded-xl font-bold text-sm tracking-wide flex items-center justify-center gap-2 transition-all ${
                      scanning
                        ? 'bg-cyan-500/20 border border-cyan-400/50 text-cyan-200 cursor-wait'
                        : canScan
                          ? 'bg-gradient-to-r from-cyan-500 via-cyan-400 to-violet-500 text-slate-950 hover:brightness-110 shadow-[0_0_26px_rgba(34,211,238,0.25)]'
                          : 'bg-slate-800/80 border border-slate-700 text-slate-400 cursor-not-allowed'
                    }`}
                  >
                    {scanning ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        ANALYZING EVIDENCE…
                      </>
                    ) : localResult && canScan ? (
                      <>
                        <RefreshCw className="w-4 h-4" />
                        SCAN IMAGE AGAIN
                      </>
                    ) : !selectedFile && !previewSample && localResult ? (
                      <>
                        <CheckCircle2 className="w-4 h-4" />
                        LOADED FROM HISTORY
                      </>
                    ) : (
                      <>
                        <ScanLine className="w-4 h-4" />
                        SCAN IMAGE
                      </>
                    )}
                  </button>

                  {!selectedFile && !previewSample && localResult && (
                    <button
                      onClick={() => inputRef.current?.click()}
                      className="w-full py-2 px-4 rounded-xl bg-slate-900/90 border border-slate-700/80 hover:border-cyan-400/50 text-xs font-medium text-slate-200 inline-flex items-center justify-center gap-1.5 transition"
                    >
                      <UploadCloud className="w-3.5 h-3.5 text-cyan-400" />
                      Upload New Image to Scan
                    </button>
                  )}
                </div>

                {/* Honest Processing Stage Rail */}
                <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 p-3.5 space-y-2">
                  <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-[0.16em] text-slate-400 pb-1 border-b border-slate-800/80">
                    <span className="inline-flex items-center gap-1.5">
                      <Cpu className="w-3 h-3 text-cyan-400" />
                      FORENSIC PIPELINE
                    </span>
                    <span className={scanning ? 'text-cyan-300' : localResult ? 'text-emerald-300' : 'text-slate-500'}>
                      {scanning ? 'IN PROGRESS' : localResult ? 'COMPLETE' : 'STANDBY'}
                    </span>
                  </div>
                  <div className="space-y-1.5">
                    {PIPELINE_STAGES.map((st, idx) => {
                      const done = Boolean(localResult) && !scanning ? true : scanning && idx < activeStage;
                      const current = scanning && idx === activeStage;
                      return (
                        <div key={st.key} className="flex items-start gap-2.5 text-[11px]">
                          <div className="mt-0.5 shrink-0">
                            {done ? (
                              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                            ) : current ? (
                              <Loader2 className="w-3.5 h-3.5 text-cyan-300 animate-spin" />
                            ) : (
                              <span className="block w-3.5 h-3.5 rounded-full border border-slate-700" />
                            )}
                          </div>
                          <div className="min-w-0 leading-tight">
                            <div className={`font-mono text-[10.5px] tracking-wider ${done ? 'text-emerald-300' : current ? 'text-cyan-200 font-semibold' : 'text-slate-500'}`}>
                              {st.label}
                            </div>
                            <div className={`text-[10px] mt-0.5 ${current ? 'text-slate-300' : 'text-slate-500'}`}>
                              {st.detail}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* IMMEDIATE INLINE RESULTS DIRECTLY BELOW PREVIEW */}
      <AnimatePresence mode="wait">
        {localResult && !scanning && renderResultPanel(localResult)}
      </AnimatePresence>

      {/* Held-Out Test Samples Strip */}
      <div className="glass-panel rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-cyan-400" /> Held-Out Verification Samples
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Unseen test-split images for instant live testing. Tampered samples retain real ground-truth masks in Forensic X-Ray.
            </p>
          </div>
        </div>
        {samples.length === 0 ? (
          <div className="text-xs text-slate-500 py-3">No demo samples loaded from backend manifest.</div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {samples.map((s) => (
              <button
                key={s.id}
                disabled={scanning}
                onClick={() => handleSampleClick(s)}
                className="group rounded-xl overflow-hidden border border-slate-800 hover:border-cyan-400/60 bg-slate-950/80 transition text-left disabled:opacity-50"
              >
                <div className="aspect-[4/3] overflow-hidden relative bg-black">
                  <img src={s.image_url} alt={s.filename} className="w-full h-full object-cover group-hover:scale-105 transition duration-300" />
                  <span
                    className={`absolute top-1.5 right-1.5 text-[9.5px] font-mono px-1.5 py-0.5 rounded uppercase border ${
                      s.true_label === 'tampered'
                        ? 'bg-rose-950/85 text-rose-300 border-rose-500/40'
                        : 'bg-emerald-950/85 text-emerald-300 border-emerald-500/40'
                    }`}
                  >
                    {s.true_label === 'tampered' ? 'TP' : 'AU'}
                  </span>
                </div>
                <div className="p-2">
                  <div className="text-[11px] font-medium text-slate-200 truncate">{s.filename}</div>
                  <div className="text-[10px] text-slate-500">{s.has_gt_mask ? 'Has GT mask' : 'Test split'}</div>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
