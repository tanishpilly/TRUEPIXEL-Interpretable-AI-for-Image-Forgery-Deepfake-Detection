import React, { useEffect, useState } from 'react';
import {
  Activity,
  Dna,
  Eye,
  FileText,
  Fingerprint,
  FlaskConical,
  GitBranch,
  History,
  LayoutDashboard,
  Layers,
  Menu,
  ScanSearch,
  ShieldAlert,
  Target,
  X,
} from 'lucide-react';
import { AnimatePresence, motion } from 'framer-motion';
import { api, IS_BACKEND_UNCONFIGURED_PROD } from './services/api';
import type { DemoSample, HistorySummary, Investigation, PageId } from './types/forensics';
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

const NAV_ITEMS: { id: PageId; label: string; icon: React.ComponentType<any>; group: string }[] = [
  { id: 'command', label: 'Command Center', icon: LayoutDashboard, group: 'CORE' },
  { id: 'scanner', label: 'Image Scanner', icon: ScanSearch, group: 'CORE' },
  { id: 'pixeldna', label: 'PixelDNA Analysis', icon: Dna, group: 'FORENSICS' },
  { id: 'xray', label: 'Forensic X-Ray', icon: Eye, group: 'FORENSICS' },
  { id: 'graph', label: 'Evidence DNA Graph', icon: GitBranch, group: 'FLAGSHIP' },
  { id: 'crossexam', label: 'Cross-Examination', icon: Activity, group: 'FLAGSHIP' },
  { id: 'counterfactual', label: 'Counterfactual', icon: Target, group: 'FLAGSHIP' },
  { id: 'sandbox', label: 'Manipulation Sandbox', icon: FlaskConical, group: 'DEMO' },
  { id: 'fusion', label: 'Evidence Fusion', icon: Layers, group: 'TRUST' },
  { id: 'uncertainty', label: 'Uncertainty Shield', icon: ShieldAlert, group: 'TRUST' },
  { id: 'passport', label: 'Trust Passport', icon: Fingerprint, group: 'TRUST' },
  { id: 'history', label: 'History', icon: History, group: 'RECORDS' },
  { id: 'reports', label: 'PDF Reports', icon: FileText, group: 'RECORDS' },
];

const NAV_GROUPS = ['CORE', 'FORENSICS', 'FLAGSHIP', 'DEMO', 'TRUST', 'RECORDS'];

export default function App() {
  const [page, setPage] = useState<PageId>('scanner');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [modelsStatus, setModelsStatus] = useState<any>(null);
  const [datasetsStatus, setDatasetsStatus] = useState<any>(null);
  const [samples, setSamples] = useState<DemoSample[]>([]);
  const [history, setHistory] = useState<HistorySummary[]>([]);
  const [activeInv, setActiveInv] = useState<Investigation | null>(null);
  const [backendErr, setBackendErr] = useState<string | null>(null);

  const loadSystemState = async () => {
    if (IS_BACKEND_UNCONFIGURED_PROD) {
      setBackendErr(
        'TRUEPIXEL ML backend is not connected yet. Deploy the FastAPI Docker backend (Render / Railway / HF Spaces) and set VITE_API_BASE_URL in Vercel Environment Variables, then redeploy.'
      );
      return;
    }
    try {
      setBackendErr(null);
      const [m, d, h, s] = await Promise.all([
        api.modelsStatus(),
        api.datasetsStatus(),
        api.history(),
        api.samples(),
      ]);
      setModelsStatus(m);
      setDatasetsStatus(d);
      setHistory(h.items || []);
      setSamples(s.samples || []);
    } catch (e: any) {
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
      const inv = await api.getInvestigation(id);
      setActiveInv(inv);
      setPage('scanner');
      setMobileNavOpen(false);
    } catch (e: any) {
      setBackendErr(e.message);
    }
  };

  const handleDeleteInvestigation = async (id: string) => {
    try {
      await api.deleteInvestigation(id);
      if (activeInv?.id === id) setActiveInv(null);
      const h = await api.history();
      setHistory(h.items || []);
    } catch (e: any) {
      setBackendErr(e.message);
    }
  };

  const commforReady = Boolean(modelsStatus?.commfor_ai_detector?.loaded);
  const casiaReady = Boolean(modelsStatus?.forgery_detector?.loaded);

  const renderSidebarContent = () => (
    <>
      <div className="p-4 border-b border-slate-800/70">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500/90 to-violet-600/90 border border-cyan-300/30 flex items-center justify-center shadow-lg shadow-cyan-950/60">
              <Dna className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="font-extrabold tracking-[0.06em] text-white text-[15px] leading-none">TRUEPIXEL</div>
              <div className="text-[9.5px] font-mono text-cyan-400/90 mt-1 tracking-[0.14em]">FORENSIC LAB v1.0</div>
            </div>
          </div>
          <button
            onClick={() => setMobileNavOpen(false)}
            className="lg:hidden p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Live detector readiness pill */}
        <div className="mt-3.5 rounded-lg bg-slate-950/80 border border-slate-800/80 px-2.5 py-2 flex items-center justify-between text-[10px] font-mono">
          <span className="inline-flex items-center gap-1.5 text-slate-400">
            <span className={`w-1.5 h-1.5 rounded-full ${commforReady ? 'bg-emerald-400 animate-pulse-soft' : 'bg-amber-400'}`} />
            CF384 {commforReady ? 'LIVE' : 'WAIT'}
          </span>
          <span className="text-slate-700">|</span>
          <span className="inline-flex items-center gap-1.5 text-slate-400">
            <span className={`w-1.5 h-1.5 rounded-full ${casiaReady ? 'bg-cyan-400 animate-pulse-soft' : 'bg-amber-400'}`} />
            CASIA {casiaReady ? 'LIVE' : 'WAIT'}
          </span>
        </div>
      </div>

      <nav className="flex-1 overflow-y-auto px-2.5 py-3 space-y-4">
        {NAV_GROUPS.map((group) => (
          <div key={group} className="space-y-0.5">
            <div className="px-2.5 pb-1 text-[9.5px] font-mono tracking-[0.2em] text-slate-500">{group}</div>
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
                  className={`relative w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-xs font-medium transition-all ${
                    active
                      ? 'bg-gradient-to-r from-cyan-500/15 via-violet-500/12 to-transparent text-white border border-cyan-500/30'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/45 border border-transparent'
                  }`}
                >
                  {active && (
                    <span className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] rounded-full bg-gradient-to-b from-cyan-400 to-violet-500" />
                  )}
                  <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-cyan-300' : 'text-slate-500'}`} />
                  <span className="truncate">{item.label}</span>
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="p-3 border-t border-slate-800/70 text-[11px]">
        {activeInv ? (
          <button
            onClick={() => {
              setPage('scanner');
              setMobileNavOpen(false);
            }}
            className="w-full text-left rounded-lg bg-slate-950/90 border border-slate-800 hover:border-cyan-500/40 p-2.5 space-y-1 transition"
          >
            <div className="flex items-center justify-between">
              <span className="text-[9.5px] font-mono tracking-[0.14em] text-cyan-400">ACTIVE CASE</span>
              <span className="text-[9px] font-mono text-slate-500">{activeInv.width}×{activeInv.height}</span>
            </div>
            <div className="font-medium text-white truncate">{activeInv.filename}</div>
            <div className="text-[10px] font-mono text-slate-400 truncate">{activeInv.id}</div>
          </button>
        ) : (
          <div className="text-[10px] font-mono text-slate-500 text-center py-1 tracking-wider">READY FOR INGESTION</div>
        )}
      </div>
    </>
  );

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-[#04060A] text-slate-100">
      {/* Mobile Header */}
      <header className="lg:hidden sticky top-0 z-30 flex items-center justify-between px-4 py-3 bg-[#070A11]/95 backdrop-blur-md border-b border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500 to-violet-600 flex items-center justify-center">
            <Dna className="w-4 h-4 text-white" />
          </div>
          <div>
            <div className="font-extrabold tracking-[0.06em] text-white text-sm leading-none">TRUEPIXEL</div>
            <div className="text-[9px] font-mono text-cyan-400 mt-0.5">FORENSIC WORKSTATION</div>
          </div>
        </div>
        <button
          onClick={() => setMobileNavOpen(true)}
          className="p-2 rounded-lg bg-slate-900 border border-slate-700/80 text-slate-200"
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
            className="lg:hidden fixed inset-0 z-40 bg-black/70 backdrop-blur-sm"
            onClick={() => setMobileNavOpen(false)}
          >
            <motion.aside
              initial={{ x: -260 }}
              animate={{ x: 0 }}
              exit={{ x: -260 }}
              transition={{ duration: 0.2 }}
              onClick={(e) => e.stopPropagation()}
              className="w-64 max-w-[82vw] h-full bg-[#070A11] border-r border-slate-800 flex flex-col"
            >
              {renderSidebarContent()}
            </motion.aside>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex w-60 shrink-0 bg-[#070A11] border-r border-slate-800/75 flex-col sticky top-0 h-screen">
        {renderSidebarContent()}
      </aside>

      {/* Main Forensic Workspace */}
      <main className="flex-1 min-w-0 p-4 sm:p-6 lg:p-8 cyber-grid">
        {backendErr && (
          <div className="mb-4 max-w-7xl mx-auto rounded-xl bg-rose-500/12 border border-rose-500/35 px-4 py-2.5 text-xs text-rose-200 flex items-center justify-between gap-3">
            <span>Backend connection error: {backendErr}</span>
            <button onClick={loadSystemState} className="underline font-semibold shrink-0">Retry</button>
          </div>
        )}
        <AnimatePresence mode="wait">
          <motion.div
            key={page}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -5 }}
            transition={{ duration: 0.16 }}
            className="max-w-7xl mx-auto"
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
            {page === 'pixeldna' && <PixelDnaPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'xray' && <ForensicXRayPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'graph' && <EvidenceGraphPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'crossexam' && <CrossExamPage investigation={activeInv} onUpdated={handleInvestigated} onNavigate={setPage} />}
            {page === 'counterfactual' && <CounterfactualPage investigation={activeInv} onUpdated={handleInvestigated} onNavigate={setPage} />}
            {page === 'sandbox' && <SandboxPage activeInvestigation={activeInv} samples={samples} onInvestigated={handleInvestigated} onNavigate={setPage} />}
            {page === 'fusion' && <EvidenceFusionPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'uncertainty' && <UncertaintyShieldPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'passport' && <TrustPassportPage investigation={activeInv} onNavigate={setPage} />}
            {page === 'history' && <HistoryPage history={history} onOpen={handleOpenInvestigation} onDelete={handleDeleteInvestigation} />}
            {page === 'reports' && <ReportsPage investigation={activeInv} onNavigate={setPage} />}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}
