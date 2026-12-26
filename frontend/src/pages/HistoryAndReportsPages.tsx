import React, { useState } from 'react';
import { Download, FileJson, FileText, Loader2, Trash2 } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader, VerdictBadge } from '../components/ShellComponents';
import { api } from '../services/api';
import type { HistorySummary, Investigation, PageId } from '../types/forensics';

export function HistoryPage({
  history,
  onOpen,
  onDelete,
}: {
  history: HistorySummary[];
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
}) {
  const [filter, setFilter] = useState<string>('all');
  const shown = filter === 'all' ? history : history.filter((h) => h.source_type === filter);

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="PERSISTED SQLITE ARCHIVE"
        title="Investigation History"
        subtitle="Browse, filter, re-open, or delete stored investigations. User uploads, dataset samples, and sandbox-generated demonstrations are strictly tagged separately."
        action={
          <div className="flex gap-1.5">
            {['all', 'user_upload', 'dataset_sample', 'sandbox_generated'].map((f) => (
              <button
                key={f}
                onClick={() => setFilter(f)}
                className={`px-3 py-1.5 rounded-lg text-[11px] font-mono border ${
                  filter === f ? 'bg-violet-500/25 border-violet-400 text-white' : 'glass-panel text-slate-400 hover:text-white'
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        }
      />

      <div className="glass-panel rounded-2xl overflow-x-auto">
        {shown.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-400">No matching investigations stored.</div>
        ) : (
          <table className="w-full text-xs">
            <thead>
              <tr className="text-slate-400 border-b border-slate-800 bg-slate-900/40">
                <th className="text-left p-3">Case</th>
                <th className="text-left p-3">Source Tag</th>
                <th className="text-left p-3">Primary AI Score</th>
                <th className="text-left p-3">CASIA Edit Check</th>
                <th className="text-left p-3">Verdict</th>
                <th className="text-left p-3">Timestamp</th>
                <th className="text-right p-3">Actions</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((h) => (
                <tr key={h.id} className="border-b border-slate-800/50 hover:bg-slate-800/30">
                  <td className="p-3 flex items-center gap-3">
                    <img src={h.thumbnail_url} alt="" className="w-10 h-10 rounded object-cover border border-slate-700" />
                    <div>
                      <div className="font-semibold text-white">{h.filename}</div>
                      <div className="font-mono text-[10px] text-slate-500">{h.id} • {h.sha256.slice(0, 12)}…</div>
                    </div>
                  </td>
                  <td className="p-3 font-mono text-[10px] text-slate-300">{h.source_type}</td>
                  <td className="p-3 font-mono text-violet-300">
                    {h.ai_score !== null && h.ai_score !== undefined ? `${(h.ai_score * 100).toFixed(1)}%` : '—'}
                    {h.ai_detector === 'commfor_ai_detector' && <span className="ml-1 text-[9px] text-slate-500">CF384</span>}
                    {h.ai_detector === 'ai_generated_detector' && <span className="ml-1 text-[9px] text-slate-500">CIFAKE</span>}
                  </td>
                  <td className="p-3 font-mono text-cyan-300">{h.forgery_score !== null ? `${(h.forgery_score * 100).toFixed(1)}%` : '—'}</td>
                  <td className="p-3"><VerdictBadge verdict={h.final_verdict} /></td>
                  <td className="p-3 text-slate-400">{new Date(h.created_at).toLocaleString()}</td>
                  <td className="p-3 text-right space-x-2">
                    <button onClick={() => onOpen(h.id)} className="px-3 py-1 rounded bg-violet-500/20 border border-violet-500/35 text-violet-200 hover:bg-violet-500/35">
                      Open
                    </button>
                    <button onClick={() => onDelete(h.id)} className="p-1.5 rounded bg-rose-500/10 border border-rose-500/25 text-rose-300 hover:bg-rose-500/25">
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

export function ReportsPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  const [busy, setBusy] = useState<'pdf' | 'json' | null>(null);
  const [downloadLink, setDownloadLink] = useState<{ format: string; url: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!investigation) return <EmptyInvestigationState moduleName="PDF Investigation Reports" onNavigate={onNavigate} />;

  const handleExport = async (fmt: 'pdf' | 'json') => {
    setError(null);
    setBusy(fmt);
    try {
      const res = await api.exportReport(investigation.id, fmt);
      setDownloadLink({ format: fmt.toUpperCase(), url: res.download_url });
      window.open(res.download_url, '_blank');
    } catch (e: any) {
      setError(e.message || 'Export failed.');
    } finally {
      setBusy(null);
    }
  };

  const sections = [
    '1. Investigation ID',
    '2. Original Image Fingerprint (SHA-256 + dHash)',
    '3. Image Metadata & Provenance',
    '4. AI-Generated Detection Results',
    '5. Image Manipulation Results',
    '6. Forensic X-Ray Overlays',
    '7. PixelDNA 6-Test Results',
    '8. Cross-Examination Stability Log',
    '9. Evidence DNA Graph Summary',
    '10. Counterfactual Investigation Findings',
    '11. Supporting & Contradictory Evidence',
    '12. Uncertainty Shield Assessment',
    '13. Methodological Limitations',
    '14. Final Assessment & Reasoning',
  ];

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="EXPORTABLE FORENSIC DOSSIER"
        title="Unified Forensic Investigation Report"
        subtitle="Generate and download a real 14-section PDF or structured JSON report built directly from stored SQLite investigation records."
        action={
          <div className="flex gap-2">
            <button
              onClick={() => handleExport('pdf')}
              disabled={busy !== null}
              className="px-4 py-2 rounded-lg bg-gradient-to-r from-violet-600 to-cyan-500 text-xs font-semibold text-white inline-flex items-center gap-1.5"
            >
              {busy === 'pdf' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileText className="w-3.5 h-3.5" />}
              Export PDF Report
            </button>
            <button
              onClick={() => handleExport('json')}
              disabled={busy !== null}
              className="px-4 py-2 rounded-lg glass-panel text-xs text-slate-200 inline-flex items-center gap-1.5 hover:border-cyan-400/50"
            >
              {busy === 'json' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileJson className="w-3.5 h-3.5" />}
              Export JSON
            </button>
          </div>
        }
      />

      {error && <div className="rounded-xl bg-rose-500/15 border border-rose-500/35 px-4 py-3 text-sm text-rose-200">{error}</div>}
      {downloadLink && (
        <div className="rounded-xl bg-emerald-500/15 border border-emerald-500/35 px-4 py-3 text-xs text-emerald-200 flex items-center justify-between">
          <span>Generated {downloadLink.format} report for <strong>{investigation.id}</strong>.</span>
          <a href={downloadLink.url} download className="inline-flex items-center gap-1 underline font-semibold">
            <Download className="w-3.5 h-3.5" /> Download again
          </a>
        </div>
      )}

      <div className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-4">
          <div>
            <div className="font-mono text-xs text-cyan-400">{investigation.id}</div>
            <div className="text-lg font-bold text-white">{investigation.filename}</div>
          </div>
          <VerdictBadge verdict={investigation.final_verdict} large />
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
          {sections.map((s) => (
            <div key={s} className="rounded-lg bg-slate-900/70 border border-slate-800 px-3 py-2 text-slate-200">
              {s}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
