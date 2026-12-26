import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  Check,
  CheckCircle2,
  Copy,
  FileImage,
  FlaskConical,
  Loader2,
  RefreshCw,
  RotateCcw,
  ScanLine,
  Shield,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
} from 'lucide-react';
import { IndicatorPill, InlineAlert, SectionHeader } from '../components/ShellComponents';
import { api } from '../services/api';
import type { DemoSample, Investigation, PageId } from '../types/forensics';

const PIPELINE_STAGES = [
  { key: 'ingest', num: '01', label: 'Image Ingestion', detail: 'Magic bytes, EXIF orientation & SHA-256 fingerprint' },
  { key: 'pixel', num: '02', label: 'Pixel Analysis', detail: 'Noise residuals, ELA, edge coherence & ORB copy-move' },
  { key: 'ai', num: '03', label: 'AI Detection', detail: 'CommFor-384 (or CIFAKE 32×32 for tiny inputs)' },
  { key: 'crosscheck', num: '04', label: 'Manipulation Check', detail: 'Independent CASIA V2 splicing & edit inspection' },
  { key: 'verdict', num: '05', label: 'Final Ruling', detail: 'Evidence Fusion, calibration band & uncertainty audit' },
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
    return (
      <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#6F9E7E]/40 bg-[#5E8F6E]/10 text-[#9CC7A8] tracking-[0.08em]">
        IN DOMAIN
      </span>
    );
  }
  if (dom === 'caution_upscaled') {
    return (
      <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#C48F3F]/40 bg-[#C48F3F]/10 text-[#E0BC7A] tracking-[0.08em]">
        UPSCALE CAUTION
      </span>
    );
  }
  if (dom === 'in_domain_center_crop_note') {
    return (
      <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#A39B90]/40 bg-[#2A2723]/50 text-[#D7D1C8] tracking-[0.08em]">
        CENTER CROP
      </span>
    );
  }
  if (dom === 'aspect_ratio_shift') {
    return (
      <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#C48F3F]/40 bg-[#C48F3F]/10 text-[#E0BC7A] tracking-[0.08em]">
        ASPECT SHIFT
      </span>
    );
  }
  if (dom.startsWith('out_of_domain')) {
    return (
      <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#C48F3F]/40 bg-[#1D1811] text-[#E0BC7A] tracking-[0.08em]">
        OUT OF DOMAIN
      </span>
    );
  }
  return (
    <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#3C3731] bg-[#1E1B18] text-[#9E978C] tracking-[0.08em]">
      UNAVAILABLE
    </span>
  );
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

  // Honest stage pacing while single HTTP request is in flight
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

      if (myToken !== scanTokenRef.current) return;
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
      setError(
        e?.message ||
          'Image scan failed. Verify the file is a valid image (JPEG, PNG, TIFF, BMP, WEBP ≤ 15 MB) and the backend is running.'
      );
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
    localResult?.image_format ||
    selectedFile?.type?.replace('image/', '').toUpperCase() ||
    displayedFilename.split('.').pop()?.toUpperCase() ||
    'IMAGE';
  const hasStaged = Boolean(displayedPreviewUrl);
  const canScan = Boolean(selectedFile || previewSample) && !scanning;

  const copySha = (sha: string) => {
    navigator.clipboard
      ?.writeText(sha)
      .then(() => {
        setCopiedHash(true);
        window.setTimeout(() => setCopiedHash(false), 1800);
      })
      .catch(() => {});
  };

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
      ? sb.commfor_domain_status ||
        (minDim < 128 ? 'out_of_domain_upscaled' : minDim < 384 ? 'caution_upscaled' : 'in_domain')
      : sb.cifake_domain_status || (maxDim > 64 ? 'out_of_domain_downscaled' : 'in_domain');
    const casiaDom = sb.casia_domain_status || (maxDim <= 64 ? 'out_of_domain_upscaled' : 'in_domain');

    const pProbs = (primaryDet?.probabilities || {}) as Record<string, number>;
    const pCal = primaryDet?.score;
    const pRaw = pProbs.raw_ai_generated;
    const pPct = pCal !== null && pCal !== undefined ? Math.max(0, Math.min(100, pCal * 100)) : null;

    const fProbs = (forg?.probabilities || {}) as Record<string, number>;
    const fCal = forg?.score;
    const fRaw = fProbs.raw_tampered;
    const fPct = fCal !== null && fCal !== undefined ? Math.max(0, Math.min(100, fCal * 100)) : null;
    const manipStatus = (
      mf?.status ||
      (fCal !== null && fCal !== undefined
        ? fCal >= 0.65
          ? 'tampered'
          : fCal <= 0.35
            ? 'authentic'
            : 'borderline'
        : 'unavailable')
    ).toLowerCase();

    const copyMoveTest = inv.forensics.find((t) => t.test_name === 'copy_move');
    const noiseTest = inv.forensics.find((t) => t.test_name === 'noise');
    const elaTest = inv.forensics.find((t) => t.test_name === 'compression_ela');
    const edgeTest = inv.forensics.find((t) => t.test_name === 'edge');
    const metaTest = inv.forensics.find((t) => t.test_name === 'metadata');

    const uncertaintyFlags = inv.uncertainty?.flags || [];
    const domainWarnings = uncertaintyFlags.filter((u) =>
      [
        'commfor_upscale_caution',
        'commfor_center_crop_note',
        'jpeg_recall_caveat',
        'cifake_resolution_mismatch',
        'low_resolution',
        'casia_aspect_ratio_shift',
        'lossless_ela_caveat',
      ].includes(u.code)
    );

    const heroCfg =
      verdictKind === 'real'
        ? {
            panelClass: 'verdict-panel-real',
            textClass: 'text-[#9CC7A8]',
            iconClass: 'text-[#73A584] border-[#6F9E7E]/40 bg-[#1B221D]',
            eyebrow: 'FINDING — AUTHENTIC ORIGIN',
            barBg: '#6F9E7E',
            Icon: ShieldCheck,
          }
        : verdictKind === 'ai'
          ? {
              panelClass: 'verdict-panel-ai',
              textClass: 'text-[#E49A9A]',
              iconClass: 'text-[#C96060] border-[#B84F4F]/45 bg-[#221716]',
              eyebrow: 'FINDING — SYNTHETIC ORIGIN',
              barBg: '#B84F4F',
              Icon: Bot,
            }
          : {
              panelClass: 'verdict-panel-inconclusive',
              textClass: 'text-[#E0BC7A]',
              iconClass: 'text-[#C99646] border-[#C48F3F]/45 bg-[#211B13]',
              eyebrow: 'FINDING — ABSTAINED / UNCERTAIN',
              barBg: '#C48F3F',
              Icon: AlertTriangle,
            };

    const HeroIcon = heroCfg.Icon;

    const manipTone =
      manipStatus === 'tampered'
        ? 'bg-[#B84A4A]/14 text-[#E09393] border-[#B84A4A]/45'
        : manipStatus === 'authentic'
          ? 'bg-[#5E8F6E]/14 text-[#9CC7A8] border-[#6F9E7E]/40'
          : manipStatus === 'borderline'
            ? 'bg-[#C48F3F]/14 text-[#E0BC7A] border-[#C48F3F]/40'
            : 'bg-[#2A2723]/50 text-[#9E978C] border-[#3C3731]';

    const manipBarBg =
      manipStatus === 'tampered'
        ? '#B84F4F'
        : manipStatus === 'authentic'
          ? '#6F9E7E'
          : '#C48F3F';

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
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -8 }}
        transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
        className="space-y-6"
      >
        {/* 1. HERO VERDICT RULING */}
        <div className={`${heroCfg.panelClass} p-6 lg:p-8`}>
          <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-6">
            <div className="flex items-start gap-4 min-w-0">
              <div className={`w-12 h-12 border flex items-center justify-center shrink-0 mt-0.5 ${heroCfg.iconClass}`}>
                <HeroIcon className="w-5 h-5" />
              </div>
              <div className="min-w-0 space-y-2">
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[10px] font-mono tracking-[0.2em] text-[#9E978C]">
                  <span>{heroCfg.eyebrow}</span>
                  <span className="text-[#3C3731]">/</span>
                  <span className="text-[#C96A3A]">{inv.id}</span>
                </div>
                <h2 className={`font-editorial text-4xl sm:text-5xl tracking-[0.01em] leading-[1.02] ${heroCfg.textClass}`}>
                  {inv.final_verdict}
                </h2>
                <p className="text-[13.5px] text-[#D7D1C8] leading-relaxed max-w-3xl pt-1">
                  {inv.verdict_summary}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap lg:flex-col items-center lg:items-stretch gap-2 shrink-0">
              {canScan && (
                <button
                  onClick={runScan}
                  className="px-4 py-2 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A]/70 text-[11.5px] font-medium text-[#F2EFE9] inline-flex items-center justify-center gap-1.5 transition"
                >
                  <RefreshCw className="w-3.5 h-3.5 text-[#C96A3A]" /> Scan Again
                </button>
              )}
              <button
                onClick={() => {
                  resetAll();
                  inputRef.current?.click();
                }}
                className="px-4 py-2 bg-transparent border border-[#3C3731] hover:border-[#F2EFE9]/50 text-[11.5px] font-medium text-[#A39B90] hover:text-[#F2EFE9] inline-flex items-center justify-center gap-1.5 transition"
              >
                <UploadCloud className="w-3.5 h-3.5" /> New Image
              </button>
            </div>
          </div>

          {/* Evidence ledger strip */}
          <div className="mt-6 pt-4 border-t border-[#2A2723] flex flex-wrap items-center gap-x-6 gap-y-2 text-[10.5px] font-mono text-[#9E978C]">
            <span className="inline-flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5 text-[#73A584]" />
              SHA-256:{' '}
              <span className="text-[#F2EFE9]">
                {inv.sha256.slice(0, 16)}…{inv.sha256.slice(-6)}
              </span>
              <button
                onClick={() => copySha(inv.sha256)}
                className="ml-0.5 text-[#70695F] hover:text-[#C96A3A] transition"
                title="Copy full SHA-256"
              >
                {copiedHash ? <Check className="w-3.5 h-3.5 text-[#73A584]" /> : <Copy className="w-3.5 h-3.5" />}
              </button>
            </span>
            <span>
              UNCERTAINTY:{' '}
              <strong
                className={
                  inv.uncertainty?.level === 'high'
                    ? 'text-[#E09393]'
                    : inv.uncertainty?.level === 'moderate'
                      ? 'text-[#E0BC7A]'
                      : 'text-[#9CC7A8]'
                }
              >
                {(inv.uncertainty?.level || 'UNKNOWN').toUpperCase()}
              </strong>
            </span>
            <span>
              SOURCE: <strong className="text-[#F2EFE9] uppercase">{inv.source_type}</strong>
            </span>
            {inv.sample_true_label && (
              <span>
                GROUND TRUTH: <strong className="text-[#C96A3A] uppercase">{inv.sample_true_label}</strong>
              </span>
            )}
          </div>
        </div>

        {/* 2. TWO STRICTLY INDEPENDENT ANALYSIS SECTIONS */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* SECTION A: AI GENERATION ANALYSIS */}
          <div className="lab-panel border-t-2 border-t-[#C96A3A] p-6 space-y-5 flex flex-col">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#C96A3A]">
                  Section A · Origin Classification
                </div>
                <h3 className="text-lg font-semibold text-[#F2EFE9] mt-1 tracking-tight">
                  AI Generation Analysis
                </h3>
              </div>
              {primaryDet?.status === 'completed' ? domainBadge(pDom) : domainBadge('unavailable')}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-px bg-[#2A2723] border border-[#2A2723] text-xs">
              <div className="bg-[#13110F] p-3">
                <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#70695F]">Detector</div>
                <div className="font-medium text-[#F2EFE9] mt-1 truncate">
                  {primaryIsCommfor ? 'OwensLab CommFor-384' : 'CIFAKE ResNet32'}
                </div>
                <div className="text-[10px] font-mono text-[#8E877D] mt-0.5">
                  {primaryIsCommfor ? 'ViT-S/16 @ 384×384' : 'Native 32×32 CNN'}
                </div>
              </div>
              <div className="bg-[#13110F] p-3">
                <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#70695F]">Model Version</div>
                <div className="font-mono text-[10.5px] text-[#D7D1C8] mt-1 break-all leading-snug">
                  {primaryDet?.model_version || 'unavailable'}
                </div>
              </div>
            </div>

            {primaryDet?.status === 'completed' && pPct !== null ? (
              <div className="bg-[#13110F] border border-[#2A2723] p-4 space-y-3.5">
                <div className="flex flex-wrap items-end justify-between gap-2">
                  <div>
                    <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">
                      {primaryIsCommfor ? 'Calibrated Score (Val-Platt)' : 'Calibrated Score'}
                    </div>
                    <div className="text-3xl font-semibold font-mono text-[#F2EFE9] tracking-tight mt-1">
                      {pPct.toFixed(1)}%
                      <span className="text-[11px] font-sans font-normal text-[#8E877D] ml-2">
                        AI-generated probability
                      </span>
                    </div>
                  </div>
                  {pRaw !== undefined && (
                    <div className="text-right">
                      <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#70695F]">
                        Raw Output
                      </div>
                      <div className="text-sm font-mono text-[#D7D1C8] mt-0.5">
                        {(pRaw * 100).toFixed(1)}%
                      </div>
                    </div>
                  )}
                </div>

                {/* Architectural 3-zone hairline gauge */}
                <div className="space-y-1.5">
                  <div className="relative h-2 bg-[#23201C] overflow-hidden">
                    <div className="absolute inset-y-0 left-[35%] w-px bg-[#F2EFE9]/35 z-10" />
                    <div className="absolute inset-y-0 left-[65%] w-px bg-[#F2EFE9]/35 z-10" />
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${pPct}%` }}
                      transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}
                      className="h-full"
                      style={{ backgroundColor: heroCfg.barBg }}
                    />
                  </div>
                  <div className="flex justify-between text-[9.5px] font-mono text-[#8E877D]">
                    <span className="text-[#9CC7A8]/85">0–35% Real</span>
                    <span className="text-[#E0BC7A]/85">35–65% Inconclusive</span>
                    <span className="text-[#E09393]/85">65–100% AI-Gen</span>
                  </div>
                </div>
              </div>
            ) : (
              <InlineAlert tone="warn">
                {primaryDet?.explanation || 'Primary AI-generated detector is unavailable for this investigation.'}
              </InlineAlert>
            )}

            <div className="text-[12.5px] text-[#B8B0A5] leading-relaxed space-y-1">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#70695F]">
                Confidence &amp; Uncertainty Explanation
              </div>
              <p>{primaryDet?.explanation || inv.verdict_summary}</p>
            </div>

            {domainWarnings.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#E0BC7A]">
                  Domain Warnings
                </div>
                <div className="space-y-1.5">
                  {domainWarnings.map((w, idx) => (
                    <div
                      key={idx}
                      className="bg-[#1B1711] border border-[#C48F3F]/30 px-3 py-2 text-[11px] text-[#E3C68F] flex items-start gap-2"
                    >
                      <AlertTriangle className="w-3.5 h-3.5 text-[#C99646] shrink-0 mt-0.5" />
                      <span>
                        <strong className="text-[#F2EFE9]">{w.title}:</strong> {w.detail}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {primaryIsCommfor && aigen && (
              <div className="mt-auto pt-3 border-t border-[#2A2723] flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-[#8E877D]">
                <span className="truncate">
                  Secondary ref. CIFAKE 32×32:{' '}
                  {aigen.status === 'completed' && aigen.score !== null
                    ? `${(aigen.score * 100).toFixed(1)}% raw`
                    : 'unavailable'}
                </span>
                <span className="text-[#E0BC7A]/90 tracking-[0.06em]">OUT OF DOMAIN · EXCLUDED</span>
              </div>
            )}
          </div>

          {/* SECTION B: IMAGE MANIPULATION ANALYSIS */}
          <div className="lab-panel border-t-2 border-t-[#A39B90] p-6 space-y-5 flex flex-col">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#A39B90]">
                  Section B · Independent Task
                </div>
                <h3 className="text-lg font-semibold text-[#F2EFE9] mt-1 tracking-tight">
                  Image Manipulation Analysis
                </h3>
              </div>
              <span className={`font-mono text-[9.5px] px-2 py-0.5 border tracking-[0.08em] ${manipTone}`}>
                {manipLabel}
              </span>
            </div>

            <div className="bg-[#13110F] border-l-2 border-[#C96A3A] border-y border-r border-y-[#2A2723] border-r-[#2A2723] px-3.5 py-2.5 text-[11.5px] text-[#C8C0B5] leading-snug">
              Evaluated independently of AI generation. A <strong className="text-[#9CC7A8]">REAL IMAGE</strong> may still exhibit splicing, cloning, or post-capture editing — scores are never merged.
            </div>

            <div className="bg-[#13110F] border border-[#2A2723] p-4 space-y-3.5">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">
                    CASIA V2 Forgery Detector
                  </div>
                  <div className="font-mono text-[10.5px] text-[#70695F] mt-0.5 break-all">
                    {forg?.model_version || 'unavailable'}
                  </div>
                </div>
                {domainBadge(casiaDom)}
              </div>

              {forg?.status === 'completed' && fPct !== null ? (
                <>
                  <div className="flex flex-wrap items-end justify-between gap-2">
                    <div className="text-3xl font-semibold font-mono text-[#F2EFE9] tracking-tight">
                      {fPct.toFixed(1)}%
                      <span className="text-[11px] font-sans font-normal text-[#8E877D] ml-2">
                        tampered score
                      </span>
                    </div>
                    {fRaw !== undefined && (
                      <div className="text-right">
                        <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#70695F]">
                          Raw Softmax
                        </div>
                        <div className="text-sm font-mono text-[#D7D1C8] mt-0.5">
                          {(fRaw * 100).toFixed(1)}%
                        </div>
                      </div>
                    )}
                  </div>
                  <div className="relative h-2 bg-[#23201C] overflow-hidden">
                    <div className="absolute inset-y-0 left-[35%] w-px bg-[#F2EFE9]/35 z-10" />
                    <div className="absolute inset-y-0 left-[65%] w-px bg-[#F2EFE9]/35 z-10" />
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${fPct}%` }}
                      transition={{ duration: 0.6, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
                      className="h-full"
                      style={{ backgroundColor: manipBarBg }}
                    />
                  </div>
                  <div className="text-[12px] text-[#B8B0A5] leading-relaxed">
                    {mf?.summary || forg.explanation}
                  </div>
                </>
              ) : (
                <div className="text-xs text-[#9E978C]">
                  {forg?.explanation || 'CASIA V2 manipulation detector is unavailable.'}
                </div>
              )}
            </div>

            {/* PixelDNA signals ledger */}
            <div className="space-y-2 mt-auto">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.16em] text-[#70695F]">
                PixelDNA Heuristic Indicators
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-px bg-[#2A2723] border border-[#2A2723]">
                {[
                  { title: 'ORB Copy-Move', t: copyMoveTest },
                  { title: 'Noise Consistency', t: noiseTest },
                  { title: 'Compression (ELA)', t: elaTest },
                  { title: 'Edge Coherence', t: edgeTest },
                ].map(({ title, t }) => (
                  <div key={title} className="bg-[#13110F] p-3 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-medium text-[#F2EFE9]">{title}</span>
                      <IndicatorPill level={t?.indicator_level || 'unavailable'} />
                    </div>
                    <div className="text-[10.5px] text-[#8E877D] line-clamp-2 leading-snug">
                      {t?.summary || 'Not available for this image.'}
                    </div>
                  </div>
                ))}
              </div>
              {metaTest && (
                <div className="bg-[#13110F] border border-[#2A2723] px-3 py-2 flex items-center justify-between gap-3 text-[10.5px]">
                  <span className="text-[#9E978C] truncate">
                    <strong className="text-[#D7D1C8]">Metadata:</strong> {metaTest.summary}
                  </span>
                  <IndicatorPill level={metaTest.indicator_level} />
                </div>
              )}
            </div>
          </div>
        </div>

        {/* 3. DEEP-DIVE WORKSPACE NAVIGATION */}
        <div className="lab-panel px-5 py-4 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-[#9E978C] font-mono uppercase tracking-[0.12em]">
            Continue investigation in lab modules
          </div>
          <div className="flex flex-wrap gap-2">
            {[
              { id: 'attribution' as PageId, label: 'Generator Attribution' },
              { id: 'xray' as PageId, label: 'Forensic X-Ray' },
              { id: 'pixeldna' as PageId, label: 'PixelDNA' },
              { id: 'crossexam' as PageId, label: 'Cross-Exam' },
              { id: 'graph' as PageId, label: 'DNA Graph' },
              { id: 'passport' as PageId, label: 'Trust Passport' },
              { id: 'reports' as PageId, label: 'PDF Report' },
            ].map((b) => (
              <button
                key={b.id}
                onClick={() => onNavigate(b.id)}
                className="px-3 py-1.5 bg-[#13110F] border border-[#2A2723] hover:border-[#C96A3A]/70 text-[11px] font-medium text-[#D7D1C8] hover:text-[#F2EFE9] inline-flex items-center gap-1.5 transition"
              >
                {b.label} <ArrowRight className="w-3 h-3 text-[#C96A3A]" />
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
        eyebrow="Workstation 01 · Specimen Ingestion"
        title="Image Scanner"
        subtitle="Inspect photographic evidence, examine technical metadata, and run independent AI-origin and manipulation analyses — results appear immediately below the specimen."
        action={
          hasStaged ? (
            <button
              onClick={resetAll}
              disabled={scanning}
              className="px-3.5 py-2 bg-[#171512] border border-[#2A2723] hover:border-[#C96A3A]/60 text-xs text-[#D7D1C8] hover:text-[#F2EFE9] inline-flex items-center gap-1.5 transition disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Clear Specimen
            </button>
          ) : undefined
        }
      />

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

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f) stageFile(f);
        }}
        onClick={() => !scanning && inputRef.current?.click()}
        className={`border transition-colors cursor-pointer ${
          dragOver
            ? 'border-[#C96A3A] bg-[#1D1612]'
            : hasStaged
              ? 'border-dashed border-[#3C3731] bg-[#151310] hover:border-[#C96A3A]/60 px-5 py-3'
              : 'lab-panel border-dashed border-[#3C3731] hover:border-[#C96A3A]/70 px-8 py-14 text-center'
        } ${scanning ? 'pointer-events-none opacity-60' : ''}`}
      >
        {hasStaged ? (
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2.5 text-[#D7D1C8]">
              <UploadCloud className="w-4 h-4 text-[#C96A3A] shrink-0" />
              <span>Drop a replacement specimen or click to browse</span>
            </div>
            <span className="font-mono text-[10px] text-[#70695F] tracking-[0.08em]">
              JPEG · PNG · TIFF · BMP · WEBP · MAX 15 MB
            </span>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-4 max-w-lg mx-auto">
            <div className="w-12 h-12 bg-[#1E1B18] border border-[#3C3731] flex items-center justify-center">
              <UploadCloud className="w-5 h-5 text-[#C96A3A]" />
            </div>
            <div className="space-y-1.5">
              <div className="text-base font-medium text-[#F2EFE9] tracking-tight">
                Drop evidence image or click to select file
              </div>
              <div className="text-xs text-[#9E978C] leading-relaxed">
                Verified by magic-byte inspection &amp; Pillow decode. Original bytes remain unmodified on ingestion.
              </div>
            </div>
            <div className="flex flex-wrap justify-center gap-x-4 gap-y-1 pt-2 border-t border-[#2A2723] w-full text-[10px] font-mono text-[#70695F] uppercase tracking-[0.1em]">
              <span>SHA-256 Digest</span>
              <span>·</span>
              <span>CommFor-384</span>
              <span>·</span>
              <span>CASIA V2</span>
              <span>·</span>
              <span>PixelDNA</span>
            </div>
          </div>
        )}
      </div>

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      {/* IMAGE-FIRST WORKSTATION */}
      <AnimatePresence mode="wait">
        {hasStaged && (
          <motion.div
            key={displayedPreviewUrl}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.2 }}
            className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-[#2A2723] border border-[#2A2723]"
          >
            {/* LEFT / MAIN: Specimen Light Table */}
            <div className="lg:col-span-8 bg-[#0E0D0B] p-4 sm:p-5 flex flex-col justify-between gap-4">
              <div className="crop-frame overflow-hidden bg-[#0A0908] border border-[#221F1B] relative flex items-center justify-center min-h-[300px] max-h-[540px]">
                <img
                  src={displayedPreviewUrl!}
                  alt={displayedFilename || 'Uploaded evidence preview'}
                  className={`w-full max-h-[536px] object-contain transition duration-300 ${
                    scanning ? 'brightness-[0.86] contrast-[1.04]' : ''
                  }`}
                />

                {/* Architectural corner registration marks */}
                <div className="crop-mark crop-tl" />
                <div className="crop-mark crop-tr" />
                <div className="crop-mark crop-bl" />
                <div className="crop-mark crop-br" />

                {/* Restrained precision scan sweep */}
                {scanning && (
                  <>
                    <div className="absolute inset-0 scan-mesh pointer-events-none opacity-60" />
                    <div className="scan-rule">
                      <div className="scan-veil" />
                    </div>
                    <div className="absolute top-3.5 right-3.5 px-2.5 py-1 bg-[#11100E]/90 border border-[#C96A3A]/70 text-[9.5px] font-mono text-[#E8A582] tracking-[0.14em] flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-[#C96A3A] animate-pulse-subtle" />
                      EXAMINING
                    </div>
                  </>
                )}
              </div>

              {/* Minimal specimen footer strip */}
              <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1.5 pt-1 text-[10.5px] font-mono text-[#9E978C]">
                <span className="inline-flex items-center gap-2 text-[#F2EFE9] truncate max-w-full">
                  <FileImage className="w-3.5 h-3.5 text-[#C96A3A] shrink-0" />
                  <span className="truncate">{displayedFilename || 'Evidence Image'}</span>
                </span>
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                  <span>{displayedFormat}</span>
                  <span>
                    {displayedWidth > 0 && displayedHeight > 0
                      ? `${displayedWidth} × ${displayedHeight} px`
                      : '—'}
                  </span>
                  <span>{formatBytes(displayedSizeBytes)}</span>
                </div>
              </div>
            </div>

            {/* RIGHT / SECONDARY: Inspection Controls, Metadata, Pipeline */}
            <div className="lg:col-span-4 bg-[#171512] p-5 flex flex-col justify-between gap-5">
              <div className="space-y-4">
                <div className="flex items-center justify-between border-b border-[#2A2723] pb-2.5">
                  <span className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                    Specimen Record
                  </span>
                  <span
                    className={`text-[9.5px] font-mono uppercase tracking-[0.14em] ${
                      scanning
                        ? 'text-[#E8A582]'
                        : localResult
                          ? 'text-[#9CC7A8]'
                          : 'text-[#70695F]'
                    }`}
                  >
                    {scanning ? 'In Progress' : localResult ? 'Analyzed' : 'Staged'}
                  </span>
                </div>

                {/* Spec key-value table */}
                <dl className="divide-y divide-[#23201C] text-[11.5px]">
                  <div className="py-1.5 flex justify-between gap-3">
                    <dt className="font-mono text-[#70695F] text-[10px] uppercase tracking-[0.1em]">File Size</dt>
                    <dd className="font-mono text-[#F2EFE9]">{formatBytes(displayedSizeBytes)}</dd>
                  </div>
                  <div className="py-1.5 flex justify-between gap-3">
                    <dt className="font-mono text-[#70695F] text-[10px] uppercase tracking-[0.1em]">Dimensions</dt>
                    <dd className="font-mono text-[#F2EFE9]">
                      {displayedWidth > 0 && displayedHeight > 0 ? `${displayedWidth} × ${displayedHeight}` : '—'}
                    </dd>
                  </div>
                  <div className="py-1.5 flex justify-between gap-3">
                    <dt className="font-mono text-[#70695F] text-[10px] uppercase tracking-[0.1em]">Format</dt>
                    <dd className="font-mono text-[#F2EFE9] truncate">{displayedFormat}</dd>
                  </div>
                  <div className="py-1.5 flex justify-between gap-3">
                    <dt className="font-mono text-[#70695F] text-[10px] uppercase tracking-[0.1em]">Aspect Ratio</dt>
                    <dd className="font-mono text-[#F2EFE9]">{formatRatio(displayedWidth, displayedHeight)}</dd>
                  </div>
                </dl>

                {/* Primary SCAN IMAGE action */}
                <div className="space-y-2 pt-1">
                  <button
                    onClick={runScan}
                    disabled={!canScan}
                    className={`w-full py-3 px-4 font-mono text-[11.5px] font-semibold uppercase tracking-[0.16em] flex items-center justify-center gap-2 transition ${
                      scanning
                        ? 'bg-[#261E19] border border-[#C96A3A]/55 text-[#E8A582] cursor-wait'
                        : canScan
                          ? 'bg-[#C96A3A] hover:bg-[#D87A4A] text-[#11100E]'
                          : 'bg-[#1E1B18] border border-[#2A2723] text-[#70695F] cursor-not-allowed'
                    }`}
                  >
                    {scanning ? (
                      <>
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        Analyzing Specimen…
                      </>
                    ) : localResult && canScan ? (
                      <>
                        <RefreshCw className="w-3.5 h-3.5" />
                        Scan Image Again
                      </>
                    ) : !selectedFile && !previewSample && localResult ? (
                      <>
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Loaded from Archive
                      </>
                    ) : (
                      <>
                        <ScanLine className="w-3.5 h-3.5" />
                        Scan Image
                      </>
                    )}
                  </button>

                  {!selectedFile && !previewSample && localResult && (
                    <button
                      onClick={() => inputRef.current?.click()}
                      className="w-full py-2 px-4 bg-[#13110F] border border-[#3C3731] hover:border-[#C96A3A]/60 text-[11px] font-medium text-[#D7D1C8] inline-flex items-center justify-center gap-1.5 transition"
                    >
                      <UploadCloud className="w-3.5 h-3.5 text-[#C96A3A]" />
                      Upload New Image to Scan
                    </button>
                  )}
                </div>
              </div>

              {/* Honest 5-stage forensic pipeline */}
              <div className="pt-4 border-t border-[#2A2723] space-y-2.5">
                <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#70695F]">
                  Execution Sequence
                </div>
                <div className="space-y-2">
                  {PIPELINE_STAGES.map((st, idx) => {
                    const done = Boolean(localResult) && !scanning ? true : scanning && idx < activeStage;
                    const current = scanning && idx === activeStage;
                    return (
                      <div key={st.key} className="flex items-start gap-2.5 text-[11px]">
                        <span
                          className={`font-mono text-[10px] w-5 shrink-0 pt-0.5 ${
                            done ? 'text-[#9CC7A8]' : current ? 'text-[#C96A3A]' : 'text-[#5A544C]'
                          }`}
                        >
                          {done ? '✓' : st.num}
                        </span>
                        <div className="min-w-0 flex-1 leading-tight">
                          <div className="flex items-center gap-1.5">
                            <span
                              className={`text-[11px] font-medium ${
                                done
                                  ? 'text-[#D7D1C8]'
                                  : current
                                    ? 'text-[#F2EFE9]'
                                    : 'text-[#70695F]'
                              }`}
                            >
                              {st.label}
                            </span>
                            {current && <Loader2 className="w-3 h-3 text-[#C96A3A] animate-spin" />}
                          </div>
                          <div className={`text-[10px] mt-0.5 ${current ? 'text-[#A39B90]' : 'text-[#5E5850]'}`}>
                            {st.detail}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* IMMEDIATE INLINE RESULTS */}
      <AnimatePresence mode="wait">
        {localResult && !scanning && renderResultPanel(localResult)}
      </AnimatePresence>

      {/* Held-Out Verification Samples Strip */}
      <div className="pt-4 border-t border-[#2A2723] space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-[13px] font-semibold text-[#F2EFE9] inline-flex items-center gap-2">
              <FlaskConical className="w-3.5 h-3.5 text-[#C96A3A]" /> Held-Out Verification Samples
            </h2>
            <p className="text-xs text-[#8E877D] mt-0.5">
              Unseen test-split specimens for rapid live verification. Tampered entries retain real ground-truth masks in Forensic X-Ray.
            </p>
          </div>
        </div>
        {samples.length === 0 ? (
          <div className="text-xs text-[#70695F] py-2 font-mono">No verification samples loaded from backend manifest.</div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            {samples.map((s) => (
              <button
                key={s.id}
                disabled={scanning}
                onClick={() => handleSampleClick(s)}
                className="group bg-[#171512] border border-[#2A2723] hover:border-[#C96A3A]/70 transition text-left disabled:opacity-50 overflow-hidden"
              >
                <div className="aspect-[4/3] overflow-hidden relative bg-[#0D0C0A]">
                  <img
                    src={s.image_url}
                    alt={s.filename}
                    className="w-full h-full object-cover group-hover:scale-[1.03] transition duration-300"
                  />
                  <span
                    className={`absolute top-2 right-2 text-[9px] font-mono px-1.5 py-0.5 uppercase tracking-[0.08em] border ${
                      s.true_label === 'tampered'
                        ? 'bg-[#1A1413]/90 text-[#E09393] border-[#B84F4F]/50'
                        : 'bg-[#141815]/90 text-[#9CC7A8] border-[#6F9E7E]/50'
                    }`}
                  >
                    {s.true_label === 'tampered' ? 'TP' : 'AU'}
                  </span>
                </div>
                <div className="p-2.5 border-t border-[#23201C]">
                  <div className="text-[11px] font-medium text-[#F2EFE9] truncate">{s.filename}</div>
                  <div className="text-[10px] font-mono text-[#70695F] mt-0.5">
                    {s.has_gt_mask ? 'GT mask attached' : 'Held-out split'}
                  </div>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
