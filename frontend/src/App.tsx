import React, { useEffect, useState } from 'react';
import {
  Activity,
  AudioLines,
  Cpu,
  Dna,
  Eye,
  FileText,
  Film,
  Fingerprint,
  FlaskConical,
  GitBranch,
  History,
  LayoutDashboard,
  Layers,
  Menu,
  ScanSearch,
  ShieldAlert,
  Sparkles,
  Target,
  X,
} from 'lucide-react';
import { AnimatePresence, motion } from 'framer-motion';
import { api, IS_BACKEND_UNCONFIGURED_PROD } from './services/api';
import type { DemoSample, HistorySummary, Investigation, PageId } from './types/forensics';
import { TruePixelMark } from './components/ShellComponents';
import { CommandCenterPage } from './pages/CommandCenterPage';
import { ImageScannerPage } from './pages/ImageScannerPage';
import { PixelDnaPage } from './pages/PixelDnaPage';
import { ForensicXRayPage } from './pages/ForensicXRayPage';
import { EvidenceGraphPage } from './pages/EvidenceGraphPage';
import { CrossExamPage } from './pages/CrossExamPage';
import { CounterfactualPage } from './pages/CounterfactualPage';
import { SandboxPage } from './pages/SandboxPage';
import { EvidenceFusionPage, UncertaintyShieldPage } from './pages/FusionAndUncertaintyPages';
import { TrustPassportPage } from './pages/TrustPassportPage';
import { HistoryPage, ReportsPage } from './pages/HistoryAndReportsPages';
import { GeneratorAttributionPage } from './pages/GeneratorAttributionPage';
import { VideoForensicsPage } from './pages/VideoForensicsPage';
import { VideoForensicsProvider } from './context/VideoForensicsContext';
import { WorkspaceStateProvider } from './context/WorkspaceStateContext';
import { AudioForensicsPage } from './pages/AudioForensicsPage';
import { ModelRegistryPage } from './pages/ModelRegistryPage';

const NAV_ITEMS: { id: PageId; label: string; icon: React.ComponentType<any>; group: string }[] = [
  // INVESTIGATION
  { id: 'command', label: 'Command Center', icon: LayoutDashboard, group: 'INVESTIGATION' },
  { id: 'scanner', label: 'Image Scanner', icon: ScanSearch, group: 'INVESTIGATION' },
  { id: 'attribution', label: 'Generator Attribution', icon: Sparkles, group: 'INVESTIGATION' },
  { id: 'video', label: 'Video Forensics', icon: Film, group: 'INVESTIGATION' },
  { id: 'audio', label: 'Audio Forensics', icon: AudioLines, group: 'INVESTIGATION' },
  { id: 'history', label: 'Investigation History', icon: History, group: 'INVESTIGATION' },
  // FORENSIC ANALYSIS
  { id: 'pixeldna', label: 'PixelDNA', icon: Dna, group: 'FORENSIC ANALYSIS' },
  { id: 'xray', label: 'Forensic X-Ray', icon: Eye, group: 'FORENSIC ANALYSIS' },
  { id: 'graph', label: 'Evidence DNA Graph', icon: GitBranch, group: 'FORENSIC ANALYSIS' },
  { id: 'crossexam', label: 'Cross-Examination Lab', icon: Activity, group: 'FORENSIC ANALYSIS' },
  { id: 'counterfactual', label: 'Counterfactual Investigation', icon: Target, group: 'FORENSIC ANALYSIS' },
  { id: 'sandbox', label: 'Manipulation Sandbox', icon: FlaskConical, group: 'FORENSIC ANALYSIS' },
  // INTELLIGENCE
  { id: 'fusion', label: 'Evidence Fusion', icon: Layers, group: 'INTELLIGENCE' },
  { id: 'uncertainty', label: 'Uncertainty Shield', icon: ShieldAlert, group: 'INTELLIGENCE' },
  { id: 'passport', label: 'Trust Passport', icon: Fingerprint, group: 'INTELLIGENCE' },
  { id: 'registry', label: 'Model Registry', icon: Cpu, group: 'INTELLIGENCE' },
  // REPORTING
  { id: 'reports', label: 'PDF Reports', icon: FileText, group: 'REPORTING' },
];

const NAV_GROUPS = ['INVESTIGATION', 'FORENSIC ANALYSIS', 'INTELLIGENCE', 'REPORTING'];

export default function App() {
  const [page, setPage] = useState<PageId>('scanner');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [modelsStatus, setModelsStatus] = useState<any>(null);
  const [datasetsStatus, setDatasetsStatus] = useState<any>(null);
  const [samples, setSamples] = useState<DemoSample[]>([]);
  const [history, setHistory] = useState<HistorySummary[]>([]);
  const [activeInv, setActiveInv] = useState<Investigation | null>(null);
  const [connStatus, setConnStatus] = useState<'connecting' | 'online' | 'offline'>('connecting');
  const [healthInfo, setHealthInfo] = useState<any>(null);
  const [backendErr, setBackendErr] = useState<string | null>(null);
  const [actionErr, setActionErr] = useState<string | null>(null);

  const loadSystemState = async (retryOnBlip = true) => {
    if (IS_BACKEND_UNCONFIGURED_PROD) {
      setConnStatus('offline');
      setBackendErr(
        'TRUEPIXEL ML backend is not connected yet. Deploy the FastAPI Docker backend (Render / Railway / HF Spaces) and set VITE_API_BASE_URL in Vercel Environment Variables, then redeploy.'
      );
      return;
    }
    setConnStatus('connecting');
    try {
      const [hInfo, m, d, h, s] = await Promise.all([
        api.health(),
        api.modelsStatus(),
        api.datasetsStatus(),
        api.history(),
        api.samples(),
      ]);
      setHealthInfo(hInfo);
      setModelsStatus(m);
      setDatasetsStatus(d);
      setHistory(h.items || []);
      setSamples(s.samples || []);
      setBackendErr(null);
      setConnStatus('online');
    } catch (e: any) {
      if (retryOnBlip) {
        await new Promise((r) => setTimeout(r, 2200));
        return loadSystemState(false);
      }
      setConnStatus('offline');
      setBackendErr(e.message || 'Unable to reach the TRUEPIXEL FastAPI backend.');
    }
  };

  useEffect(() => {
    loadSystemState();
  }, []);

  const handleInvestigated = (inv: Investigation | null) => {
    setActiveInv(inv);
    if (inv) {
      api.history().then((h) => setHistory(h.items || [])).catch(() => {});
    }
  };

  const handleOpenInvestigation = async (id: string) => {
    try {
      setActionErr(null);
      const inv = await api.getInvestigation(id);
      setActiveInv(inv);
      setPage('scanner');
      setMobileNavOpen(false);
    } catch (e: any) {
      setActionErr(e.message || 'Unable to load investigation.');
    }
  };

  const handleDeleteInvestigation = async (id: string) => {
    try {
      setActionErr(null);
      await api.deleteInvestigation(id);
      if (activeInv?.id === id) setActiveInv(null);
      const h = await api.history();
      setHistory(h.items || []);
    } catch (e: any) {
      setActionErr(e.message || 'Unable to delete investigation.');
    }
  };

  const commforReady = Boolean(modelsStatus?.commfor_ai_detector?.loaded);
  const casiaReady = Boolean(modelsStatus?.forgery_detector?.loaded);
  const v2LazyEnabled = healthInfo?.v2_lazy_models_enabled !== false;
  const onnxSubprocessEnabled = Boolean(healthInfo?.onnx_subprocess_v2_enabled);

  const renderSidebarContent = () => (
    <>
      {/* Brand masthead */}
      <div className="px-4 pt-5 pb-4 border-b border-[#2A2723]">
        <div className="flex items-center justify-between gap-2">
          <button
            onClick={() => {
              setPage('command');
              setMobileNavOpen(false);
            }}
            className="flex items-center gap-2.5 text-left group"
          >
            <TruePixelMark size={30} />
            <div>
              <div className="font-semibold tracking-[0.14em] text-[#F2EFE9] text-[13.5px] leading-none">
                TRUEPIXEL
              </div>
              <div className="text-[9px] font-mono text-[#9E978C] mt-1 tracking-[0.18em] uppercase">
                Forensic Lab
              </div>
            </div>
          </button>
          <button
            onClick={() => setMobileNavOpen(false)}
            className="lg:hidden p-1.5 text-[#9E978C] hover:text-[#F2EFE9] transition"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Quiet live detector & backend connection status */}
        <div className="mt-4 pt-3 border-t border-[#221F1B] space-y-2 text-[9.5px] font-mono uppercase tracking-[0.1em]">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[#A39B90]">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  connStatus === 'online'
                    ? 'bg-[#73A584]'
                    : connStatus === 'connecting'
                      ? 'bg-[#C48F3F] animate-pulse'
                      : 'bg-[#B84F4F]'
                }`}
              />
              API {connStatus === 'online' ? 'ONLINE' : connStatus === 'connecting' ? 'SYNC' : 'OFFLINE'}
            </span>
            <span className={v2LazyEnabled || onnxSubprocessEnabled ? 'text-[#9CC7A8]' : 'text-[#E0BC7A]'}>
              {connStatus === 'online' ? (v2LazyEnabled ? 'V2 FULL' : onnxSubprocessEnabled ? 'ONNX FP32' : 'V2 1GB-SAFE') : '—'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[#A39B90]">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  commforReady ? 'bg-[#73A584] animate-pulse-subtle' : 'bg-[#C48F3F]'
                }`}
              />
              CF384 {commforReady ? 'ON' : 'WAIT'}
            </span>
            <span className="text-[#3C3731]">/</span>
            <span className="inline-flex items-center gap-1.5 text-[#A39B90]">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  casiaReady ? 'bg-[#73A584] animate-pulse-subtle' : 'bg-[#C48F3F]'
                }`}
              />
              CASIA {casiaReady ? 'ON' : 'WAIT'}
            </span>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto py-4 space-y-5">
        {NAV_GROUPS.map((group) => (
          <div key={group}>
            <div className="px-4 pb-1.5 text-[9px] font-mono font-medium tracking-[0.22em] text-[#70695F]">
              {group}
            </div>
            <div className="space-y-0.5">
              {NAV_ITEMS.filter((it) => it.group === group).map((item) => {
                const Icon = item.icon;
                const active = page === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      setPage(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`relative w-full flex items-center gap-2.5 px-4 py-2 text-[12px] transition-colors ${
                      active
                        ? 'bg-[#1A1714] text-[#F2EFE9] font-medium'
                        : 'text-[#9E978C] hover:text-[#F2EFE9] hover:bg-[#151310]'
                    }`}
                  >
                    {active && (
                      <span className="absolute left-0 top-0 bottom-0 w-[2px] bg-[#C96A3A]" />
                    )}
                    <Icon
                      className={`w-3.5 h-3.5 shrink-0 ${
                        active ? 'text-[#C96A3A]' : 'text-[#70695F]'
                      }`}
                    />
                    <span className="truncate">{item.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Active case specimen readout */}
      <div className="p-3.5 border-t border-[#2A2723]">
        {activeInv ? (
          <button
            onClick={() => {
              setPage('scanner');
              setMobileNavOpen(false);
            }}
            className="w-full text-left bg-[#151310] border border-[#2A2723] hover:border-[#C96A3A]/50 p-2.5 space-y-1 transition"
          >
            <div className="flex items-center justify-between text-[9px] font-mono tracking-[0.16em]">
              <span className="text-[#C96A3A]">ACTIVE CASE</span>
              <span className="text-[#70695F]">
                {activeInv.width}×{activeInv.height}
              </span>
            </div>
            <div className="text-[11.5px] font-medium text-[#F2EFE9] truncate">
              {activeInv.filename}
            </div>
            <div className="text-[9.5px] font-mono text-[#70695F] truncate">{activeInv.id}</div>
          </button>
        ) : (
          <div className="text-[9.5px] font-mono text-[#70695F] text-center py-1 tracking-[0.16em] uppercase">
            Ready for Specimen
          </div>
        )}
      </div>
    </>
  );

  return (
    <WorkspaceStateProvider>
    <VideoForensicsProvider>
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#11100E] text-[#F2EFE9]">
      {/* Mobile Header */}
      <header className="lg:hidden sticky top-0 z-30 flex items-center justify-between px-4 py-3 bg-[#0D0C0A] border-b border-[#2A2723]">
        <button
          onClick={() => setPage('command')}
          className="flex items-center gap-2.5 text-left"
        >
          <TruePixelMark size={26} />
          <div>
            <div className="font-semibold tracking-[0.14em] text-[#F2EFE9] text-[13px] leading-none">
              TRUEPIXEL
            </div>
            <div className="text-[8.5px] font-mono text-[#9E978C] mt-0.5 tracking-[0.16em] uppercase">
              Forensic Lab
            </div>
          </div>
        </button>
        <button
          onClick={() => setMobileNavOpen(true)}
          className="p-2 bg-[#171512] border border-[#2A2723] text-[#F2EFE9]"
          aria-label="Open navigation"
        >
          <Menu className="w-4 h-4" />
        </button>
      </header>

      {/* Mobile Drawer */}
      <AnimatePresence>
        {mobileNavOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.15 }}
            className="lg:hidden fixed inset-0 z-40 bg-black/70"
            onClick={() => setMobileNavOpen(false)}
          >
            <motion.aside
              initial={{ x: -256 }}
              animate={{ x: 0 }}
              exit={{ x: -256 }}
              transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
              onClick={(e) => e.stopPropagation()}
              className="w-64 max-w-[82vw] h-full bg-[#0D0C0A] border-r border-[#2A2723] flex flex-col"
            >
              {renderSidebarContent()}
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex w-[236px] shrink-0 bg-[#0D0C0A] border-r border-[#2A2723] flex-col sticky top-0 h-screen">
        {renderSidebarContent()}
      </aside>

      {/* Main Forensic Workspace */}
      <main className="flex-1 min-w-0 px-4 py-6 sm:px-7 sm:py-8 lg:px-10 lg:py-9 lab-canvas">
        {backendErr && (
          <div className="mb-6 max-w-[1280px] mx-auto bg-[#1F1514] border border-[#B84F4F]/45 px-4 py-2.5 text-xs text-[#E5AAAA] flex items-center justify-between gap-3">
            <span>Backend connection error: {backendErr}</span>
            <button onClick={() => loadSystemState(true)} className="underline font-medium shrink-0 hover:text-[#F2EFE9]">
              Retry
            </button>
          </div>
        )}
        {actionErr && (
          <div className="mb-6 max-w-[1280px] mx-auto bg-[#1E1A12] border border-[#C48F3F]/45 px-4 py-2.5 text-xs text-[#E3C68F] flex items-center justify-between gap-3">
            <span>Action error: {actionErr}</span>
            <button onClick={() => setActionErr(null)} className="underline font-medium shrink-0 hover:text-[#F2EFE9]">
              Dismiss
            </button>
          </div>
        )}
        <AnimatePresence mode="wait">
          <motion.div
            key={page}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
            className="max-w-[1280px] mx-auto"
          >
            {page === 'command' && (
              <CommandCenterPage
                modelsStatus={modelsStatus}
                datasetsStatus={datasetsStatus}
                history={history}
                onNavigate={setPage}
                onOpenInvestigation={handleOpenInvestigation}
                onRefresh={loadSystemState}
              />
            )}
            {page === 'scanner' && (
              <ImageScannerPage
                samples={samples}
                activeInvestigation={activeInv}
                onInvestigated={handleInvestigated}
                onNavigate={setPage}
              />
            )}
            {page === 'attribution' && <GeneratorAttributionPage v2LazyEnabled={v2LazyEnabled} onnxSubprocessEnabled={onnxSubprocessEnabled} />}
            {page === 'video' && <VideoForensicsPage v2LazyEnabled={v2LazyEnabled} onnxSubprocessEnabled={onnxSubprocessEnabled} />}
            {page === 'audio' && <AudioForensicsPage v2LazyEnabled={v2LazyEnabled} />}
            {page === 'pixeldna' && <PixelDnaPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'xray' && <ForensicXRayPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'graph' && <EvidenceGraphPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'crossexam' && (
              <CrossExamPage investigation={activeInv} onUpdated={handleInvestigated} onNavigate={setPage} />
            )}
            {page === 'counterfactual' && (
              <CounterfactualPage investigation={activeInv} onUpdated={handleInvestigated} onNavigate={setPage} />
            )}
            {page === 'sandbox' && (
              <SandboxPage
                activeInvestigation={activeInv}
                samples={samples}
                onInvestigated={handleInvestigated}
                onNavigate={setPage}
              />
            )}
            {page === 'fusion' && <EvidenceFusionPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'uncertainty' && <UncertaintyShieldPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'passport' && <TrustPassportPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'registry' && <ModelRegistryPage />}
            {page === 'history' && (
              <HistoryPage history={history} onOpen={handleOpenInvestigation} onDelete={handleDeleteInvestigation} />
            )}
            {page === 'reports' && <ReportsPage investigation={activeInv} onNavigate={setPage} />}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
    </VideoForensicsProvider>
    </WorkspaceStateProvider>
  );
}
