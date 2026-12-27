import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { api } from '../services/api';
import type { DemoSample, Investigation, MultimodalCase } from '../types/forensics';

const ALLOWED_AUDIO_EXTS = ['.wav', '.mp3', '.m4a', '.flac', '.ogg'];
const MAX_AUDIO_BYTES = 30 * 1024 * 1024;

export interface ScannerState {
  selectedFile: File | null;
  previewUrl: string | null;
  previewDims: { w: number; h: number } | null;
  previewSample: DemoSample | null;
  localResult: Investigation | null;
  scanning: boolean;
  activeStage: number;
  error: string | null;
  stageFile: (file: File, onResetActive: () => void) => void;
  resetAll: (onResetActive: () => void) => void;
  syncFromActive: (inv: Investigation) => void;
  runScan: (onInvestigated: (inv: Investigation | null) => void, onDone?: () => void) => Promise<void>;
  handleSampleClick: (s: DemoSample, onInvestigated: (inv: Investigation | null) => void, onDone?: () => void) => Promise<void>;
}

export interface FileMultimodalState {
  file: File | null;
  previewUrl: string | null;
  busy: boolean;
  error: string | null;
  result: MultimodalCase | null;
  setError: (msg: string | null) => void;
  stageFile: (f: File) => void;
  clearFile: () => void;
  run: () => Promise<void>;
}

export interface WorkspaceStateContextValue {
  scanner: ScannerState;
  attribution: FileMultimodalState;
  audio: FileMultimodalState;
  historyFilter: string;
  setHistoryFilter: (v: string) => void;
  historyQuery: string;
  setHistoryQuery: (v: string) => void;
  xrayOpacity: number;
  setXrayOpacity: (v: number) => void;
  xrayMode: 'overlay' | 'sidebyside';
  setXrayMode: (v: 'overlay' | 'sidebyside') => void;
  xrayZoom: number;
  setXrayZoom: React.Dispatch<React.SetStateAction<number>>;
  xraySelectedId: string;
  setXraySelectedId: (v: string) => void;
  sandboxOperation: 'copy_move' | 'paste_object' | 'remove_region' | 'compress';
  setSandboxOperation: (v: 'copy_move' | 'paste_object' | 'remove_region' | 'compress') => void;
  sandboxSample: string;
  setSandboxSample: (v: string) => void;
  sandboxUseActive: boolean;
  setSandboxUseActive: (v: boolean) => void;
  sandboxQuality: number;
  setSandboxQuality: (v: number) => void;
  sandboxRunning: boolean;
  sandboxResult: any;
  sandboxError: string | null;
  runSandbox: (payload: Parameters<typeof api.sandboxManipulate>[0], onInvestigated?: (inv: Investigation) => void) => Promise<void>;
  cfRegion: { x: number; y: number; w: number; h: number };
  setCfRegion: (r: { x: number; y: number; w: number; h: number }) => void;
  cfMethod: string;
  setCfMethod: (m: string) => void;
  cfRunning: boolean;
  cfError: string | null;
  runCounterfactual: (invId: string, onUpdated: (inv: Investigation) => void) => Promise<void>;
  ceRunning: boolean;
  ceError: string | null;
  runCrossExam: (invId: string, onUpdated: (inv: Investigation) => void) => Promise<void>;
  reportBusy: 'pdf' | 'json' | null;
  reportLink: { invId: string; format: string; url: string } | null;
  reportError: string | null;
  runReportExport: (invId: string, fmt: 'pdf' | 'json') => Promise<void>;
}

const WorkspaceStateContext = createContext<WorkspaceStateContextValue | null>(null);

/**
 * Unified pure in-memory React state store surviving sidebar navigation.
 *
 * - Owns blob object URLs for Image Scanner, Generator Attribution, and Audio Forensics.
 * - NEVER revokes object URLs on page unmount; revokes only on replace, Clear/Reset, or disposal.
 * - NEVER writes File objects or base64 data to browser persistent storage.
 * - Guards all async analyses with in-flight & request-token refs so tab switches
 *   never trigger duplicate requests, drop finished results, or let stale calls win.
 */
export function WorkspaceStateProvider({ children }: { children: React.ReactNode }) {
  // --- Blob URL refs (single owner) ---
  const scannerUrlRef = useRef<string | null>(null);
  const attrUrlRef = useRef<string | null>(null);
  const audioUrlRef = useRef<string | null>(null);

  const revokeRef = (ref: React.MutableRefObject<string | null>) => {
    if (ref.current && ref.current.startsWith('blob:')) {
      URL.revokeObjectURL(ref.current);
    }
    ref.current = null;
  };

  useEffect(() => {
    return () => {
      revokeRef(scannerUrlRef);
      revokeRef(attrUrlRef);
      revokeRef(audioUrlRef);
    };
  }, []);

  // --- Image Scanner ---
  const [scFile, setScFile] = useState<File | null>(null);
  const [scUrl, setScUrl] = useState<string | null>(null);
  const [scDims, setScDims] = useState<{ w: number; h: number } | null>(null);
  const [scSample, setScSample] = useState<DemoSample | null>(null);
  const [scResult, setScResult] = useState<Investigation | null>(null);
  const [scScanning, setScScanning] = useState(false);
  const [scStage, setScStage] = useState<number>(-1);
  const [scError, setScError] = useState<string | null>(null);
  const scInFlightRef = useRef(false);
  const scTokenRef = useRef(0);

  useEffect(() => {
    if (!scScanning) return;
    setScStage(0);
    const timers = [
      window.setTimeout(() => setScStage((s) => (s < 1 ? 1 : s)), 380),
      window.setTimeout(() => setScStage((s) => (s < 2 ? 2 : s)), 1100),
      window.setTimeout(() => setScStage((s) => (s < 3 ? 3 : s)), 2100),
    ];
    return () => timers.forEach((t) => window.clearTimeout(t));
  }, [scScanning]);

  const scStageFile = useCallback((file: File, onResetActive: () => void) => {
    scTokenRef.current += 1;
    scInFlightRef.current = false;
    revokeRef(scannerUrlRef);
    const objUrl = URL.createObjectURL(file);
    scannerUrlRef.current = objUrl;
    setScFile(file);
    setScSample(null);
    setScUrl(objUrl);
    setScDims(null);
    setScResult(null);
    onResetActive();
    setScError(null);
    setScScanning(false);
    setScStage(-1);
    const probe = new Image();
    probe.onload = () => {
      if (scannerUrlRef.current === objUrl) {
        setScDims({ w: probe.naturalWidth, h: probe.naturalHeight });
      }
    };
    probe.onerror = () => {
      if (scannerUrlRef.current === objUrl) setScDims(null);
    };
    probe.src = objUrl;
  }, []);

  const scResetAll = useCallback((onResetActive: () => void) => {
    scTokenRef.current += 1;
    scInFlightRef.current = false;
    revokeRef(scannerUrlRef);
    setScFile(null);
    setScSample(null);
    setScUrl(null);
    setScDims(null);
    setScResult(null);
    onResetActive();
    setScError(null);
    setScScanning(false);
    setScStage(-1);
  }, []);

  const scSyncFromActive = useCallback((inv: Investigation) => {
    setScResult((prev) => (prev?.id === inv.id ? prev : inv));
  }, []);

  const scRunScan = useCallback(async (onInvestigated: (inv: Investigation | null) => void, onDone?: () => void) => {
    if (scInFlightRef.current || (!scFile && !scSample)) return;
    scInFlightRef.current = true;
    const myToken = ++scTokenRef.current;
    setScError(null);
    setScResult(null);
    setScScanning(true);
    setScStage(0);
    try {
      const inv = scFile ? await api.analyzeImage(scFile) : await api.analyzeSample(scSample!.id);
      if (myToken !== scTokenRef.current) return;
      setScStage(4);
      setScResult(inv);
      onInvestigated(inv);
      if (inv.width && inv.height) setScDims({ w: inv.width, h: inv.height });
      onDone?.();
    } catch (e: any) {
      if (myToken !== scTokenRef.current) return;
      setScError(e?.message || 'Image scan failed. Verify the file is a valid image (JPEG, PNG, TIFF, BMP, WEBP ≤ 15 MB) and the backend is running.');
      setScStage(-1);
    } finally {
      if (myToken === scTokenRef.current) {
        scInFlightRef.current = false;
        setScScanning(false);
      }
    }
  }, [scFile, scSample]);

  const scSampleClick = useCallback(async (s: DemoSample, onInvestigated: (inv: Investigation | null) => void, onDone?: () => void) => {
    if (scInFlightRef.current) return;
    scInFlightRef.current = true;
    const myToken = ++scTokenRef.current;
    revokeRef(scannerUrlRef);
    setScFile(null);
    setScSample(s);
    setScUrl(s.image_url);
    setScDims(null);
    setScResult(null);
    onInvestigated(null);
    setScError(null);
    setScScanning(true);
    setScStage(0);
    try {
      const inv = await api.analyzeSample(s.id);
      if (myToken !== scTokenRef.current) return;
      setScStage(4);
      setScResult(inv);
      onInvestigated(inv);
      setScDims({ w: inv.width, h: inv.height });
      onDone?.();
    } catch (e: any) {
      if (myToken !== scTokenRef.current) return;
      setScError(e?.message || 'Failed to analyze demo sample.');
      setScStage(-1);
    } finally {
      if (myToken === scTokenRef.current) {
        scInFlightRef.current = false;
        setScScanning(false);
      }
    }
  }, []);

  // --- Generator Attribution ---
  const [atFile, setAtFile] = useState<File | null>(null);
  const [atUrl, setAtUrl] = useState<string | null>(null);
  const [atBusy, setAtBusy] = useState(false);
  const [atError, setAtError] = useState<string | null>(null);
  const [atResult, setAtResult] = useState<MultimodalCase | null>(null);
  const atInFlightRef = useRef(false);
  const atTokenRef = useRef(0);

  const atStage = useCallback((f: File) => {
    if (atInFlightRef.current) {
      setAtError('Wait for the current attribution analysis to finish before switching files.');
      return;
    }
    revokeRef(attrUrlRef);
    const u = URL.createObjectURL(f);
    attrUrlRef.current = u;
    atTokenRef.current += 1;
    setAtFile(f);
    setAtUrl(u);
    setAtResult(null);
    setAtError(null);
  }, []);

  const atClear = useCallback(() => {
    if (atInFlightRef.current) return;
    revokeRef(attrUrlRef);
    atTokenRef.current += 1;
    setAtFile(null);
    setAtUrl(null);
    setAtResult(null);
    setAtError(null);
  }, []);

  const atRun = useCallback(async () => {
    if (!atFile || atInFlightRef.current) return;
    atInFlightRef.current = true;
    const tok = ++atTokenRef.current;
    setAtBusy(true);
    setAtError(null);
    try {
      const data = await api.analyzeGeneratorAttribution(atFile);
      if (tok === atTokenRef.current) setAtResult(data);
    } catch (e: any) {
      if (tok === atTokenRef.current) setAtError(e?.message || 'Generator attribution failed.');
    } finally {
      atInFlightRef.current = false;
      setAtBusy(false);
    }
  }, [atFile]);

  // --- Audio Forensics ---
  const [auFile, setAuFile] = useState<File | null>(null);
  const [auUrl, setAuUrl] = useState<string | null>(null);
  const [auBusy, setAuBusy] = useState(false);
  const [auError, setAuError] = useState<string | null>(null);
  const [auResult, setAuResult] = useState<MultimodalCase | null>(null);
  const auInFlightRef = useRef(false);
  const auTokenRef = useRef(0);

  const auStage = useCallback((f: File) => {
    if (auInFlightRef.current) {
      setAuError('Wait for the current audio analysis to finish before switching files.');
      return;
    }
    const lower = f.name.toLowerCase();
    if (!ALLOWED_AUDIO_EXTS.some((ext) => lower.endsWith(ext))) {
      setAuError(`Unsupported audio format. Allowed: ${ALLOWED_AUDIO_EXTS.join(', ').toUpperCase()}.`);
      return;
    }
    if (f.size === 0) {
      setAuError('Selected audio file is empty (0 bytes).');
      return;
    }
    if (f.size > MAX_AUDIO_BYTES) {
      setAuError(`Audio file exceeds 30 MB limit (${(f.size / (1024 * 1024)).toFixed(1)} MB).`);
      return;
    }
    revokeRef(audioUrlRef);
    const u = URL.createObjectURL(f);
    audioUrlRef.current = u;
    auTokenRef.current += 1;
    setAuFile(f);
    setAuUrl(u);
    setAuResult(null);
    setAuError(null);
  }, []);

  const auClear = useCallback(() => {
    if (auInFlightRef.current) return;
    revokeRef(audioUrlRef);
    auTokenRef.current += 1;
    setAuFile(null);
    setAuUrl(null);
    setAuResult(null);
    setAuError(null);
  }, []);

  const auRun = useCallback(async () => {
    if (!auFile || auInFlightRef.current) return;
    auInFlightRef.current = true;
    const tok = ++auTokenRef.current;
    setAuBusy(true);
    setAuError(null);
    try {
      const data = await api.analyzeAudio(auFile);
      if (tok === auTokenRef.current) setAuResult(data);
    } catch (e: any) {
      if (tok === auTokenRef.current) setAuError(e?.message || 'Audio analysis failed.');
    } finally {
      auInFlightRef.current = false;
      setAuBusy(false);
    }
  }, [auFile]);

  // --- History, X-Ray, Sandbox, Counterfactual, Cross-Exam, Reports ---
  const [historyFilter, setHistoryFilter] = useState('all');
  const [historyQuery, setHistoryQuery] = useState('');
  const [xrayOpacity, setXrayOpacity] = useState(0.75);
  const [xrayMode, setXrayMode] = useState<'overlay' | 'sidebyside'>('overlay');
  const [xrayZoom, setXrayZoom] = useState(1);
  const [xraySelectedId, setXraySelectedId] = useState('');

  const [sandboxOperation, setSandboxOperation] = useState<'copy_move' | 'paste_object' | 'remove_region' | 'compress'>('copy_move');
  const [sandboxSample, setSandboxSample] = useState('au_1');
  const [sandboxUseActive, setSandboxUseActive] = useState(false);
  const [sandboxQuality, setSandboxQuality] = useState(35);
  const [sandboxRunning, setSandboxRunning] = useState(false);
  const [sandboxResult, setSandboxResult] = useState<any>(null);
  const [sandboxError, setSandboxError] = useState<string | null>(null);
  const sbInFlightRef = useRef(false);

  const runSandbox = useCallback(async (payload: Parameters<typeof api.sandboxManipulate>[0], onInvestigated?: (inv: Investigation) => void) => {
    if (sbInFlightRef.current) return;
    sbInFlightRef.current = true;
    setSandboxError(null);
    setSandboxRunning(true);
    try {
      const res = await api.sandboxManipulate(payload);
      setSandboxResult(res);
      if (res.investigation) onInvestigated?.(res.investigation);
    } catch (e: any) {
      setSandboxError(e?.message || 'Sandbox failed.');
    } finally {
      sbInFlightRef.current = false;
      setSandboxRunning(false);
    }
  }, []);

  const [cfRegion, setCfRegion] = useState({ x: 0.25, y: 0.22, w: 0.3, h: 0.3 });
  const [cfMethod, setCfMethod] = useState('compare_all');
  const [cfRunning, setCfRunning] = useState(false);
  const [cfError, setCfError] = useState<string | null>(null);
  const cfInFlightRef = useRef(false);

  const runCounterfactual = useCallback(async (invId: string, onUpdated: (inv: Investigation) => void) => {
    if (cfInFlightRef.current) return;
    cfInFlightRef.current = true;
    setCfError(null);
    setCfRunning(true);
    try {
      const res = await api.runCounterfactual(invId, cfRegion, cfMethod, 'forgery_detector');
      onUpdated(res.investigation);
    } catch (e: any) {
      setCfError(e?.message || 'Counterfactual experiment failed.');
    } finally {
      cfInFlightRef.current = false;
      setCfRunning(false);
    }
  }, [cfRegion, cfMethod]);

  const [ceRunning, setCeRunning] = useState(false);
  const [ceError, setCeError] = useState<string | null>(null);
  const ceInFlightRef = useRef(false);

  const runCrossExam = useCallback(async (invId: string, onUpdated: (inv: Investigation) => void) => {
    if (ceInFlightRef.current) return;
    ceInFlightRef.current = true;
    setCeError(null);
    setCeRunning(true);
    try {
      const res = await api.runCrossExam(invId, 'forgery_detector');
      onUpdated(res.investigation);
    } catch (e: any) {
      setCeError(e?.message || 'Cross-Examination failed.');
    } finally {
      ceInFlightRef.current = false;
      setCeRunning(false);
    }
  }, []);

  const [reportBusy, setReportBusy] = useState<'pdf' | 'json' | null>(null);
  const [reportLink, setReportLink] = useState<{ invId: string; format: string; url: string } | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);
  const rpInFlightRef = useRef(false);

  const runReportExport = useCallback(async (invId: string, fmt: 'pdf' | 'json') => {
    if (rpInFlightRef.current) return;
    rpInFlightRef.current = true;
    setReportError(null);
    setReportBusy(fmt);
    try {
      const res = await api.exportReport(invId, fmt);
      setReportLink({ invId, format: fmt.toUpperCase(), url: res.download_url });
      window.open(res.download_url, '_blank');
    } catch (e: any) {
      setReportError(e?.message || 'Export failed.');
    } finally {
      rpInFlightRef.current = false;
      setReportBusy(null);
    }
  }, []);

  return (
    <WorkspaceStateContext.Provider
      value={{
        scanner: {
          selectedFile: scFile,
          previewUrl: scUrl,
          previewDims: scDims,
          previewSample: scSample,
          localResult: scResult,
          scanning: scScanning,
          activeStage: scStage,
          error: scError,
          stageFile: scStageFile,
          resetAll: scResetAll,
          syncFromActive: scSyncFromActive,
          runScan: scRunScan,
          handleSampleClick: scSampleClick,
        },
        attribution: {
          file: atFile,
          previewUrl: atUrl,
          busy: atBusy,
          error: atError,
          result: atResult,
          setError: setAtError,
          stageFile: atStage,
          clearFile: atClear,
          run: atRun,
        },
        audio: {
          file: auFile,
          previewUrl: auUrl,
          busy: auBusy,
          error: auError,
          result: auResult,
          setError: setAuError,
          stageFile: auStage,
          clearFile: auClear,
          run: auRun,
        },
        historyFilter,
        setHistoryFilter,
        historyQuery,
        setHistoryQuery,
        xrayOpacity,
        setXrayOpacity,
        xrayMode,
        setXrayMode,
        xrayZoom,
        setXrayZoom,
        xraySelectedId,
        setXraySelectedId,
        sandboxOperation,
        setSandboxOperation,
        sandboxSample,
        setSandboxSample,
        sandboxUseActive,
        setSandboxUseActive,
        sandboxQuality,
        setSandboxQuality,
        sandboxRunning,
        sandboxResult,
        sandboxError,
        runSandbox,
        cfRegion,
        setCfRegion,
        cfMethod,
        setCfMethod,
        cfRunning,
        cfError,
        runCounterfactual,
        ceRunning,
        ceError,
        runCrossExam,
        reportBusy,
        reportLink,
        reportError,
        runReportExport,
      }}
    >
      {children}
    </WorkspaceStateContext.Provider>
  );
}

export function useWorkspaceState(): WorkspaceStateContextValue {
  const ctx = useContext(WorkspaceStateContext);
  if (!ctx) throw new Error('useWorkspaceState must be used within WorkspaceStateProvider');
  return ctx;
}
