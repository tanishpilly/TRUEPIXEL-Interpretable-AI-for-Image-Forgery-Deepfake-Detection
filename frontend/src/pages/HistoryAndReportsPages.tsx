import React, { useMemo, useState } from 'react';
import { Download, FileJson, FileText, Loader2, Search, Trash2 } from 'lucide-react';
import { EmptyInvestigationState, InlineAlert, SectionHeader, VerdictBadge } from '../components/ShellComponents';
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
  const [query, setQuery] = useState<string>('');

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return history.filter((h) => {
      if (filter !== 'all' && h.source_type !== filter) return false;
      if (!q) return true;
      return (
        h.filename.toLowerCase().includes(q) ||
        h.id.toLowerCase().includes(q) ||
        h.sha256.toLowerCase().includes(q) ||
        (h.final_verdict || '').toLowerCase().includes(q)
      );
    });
  }, [history, filter, query]);

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Investigation Archive · SQLite Ledger"
        title="Investigation History"
        subtitle="Search, filter, reopen, or remove persisted forensic cases. User uploads, dataset samples, and sandbox demonstrations remain strictly separated."
      />

      {/* Search & Source Filter Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="relative flex-1 max-w-md">
          <Search className="w-3.5 h-3.5 text-[#70695F] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search filename, case ID, SHA-256, or verdict…"
            className="w-full bg-[#171512] border border-[#2A2723] focus:border-[#C96A3A] pl-9 pr-3 py-2 text-xs text-[#F2EFE9] placeholder-[#70695F] focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap border border-[#2A2723] bg-[#13110F]">
          {['all', 'user_upload', 'dataset_sample', 'sandbox_generated'].map((f, idx) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-2 text-[10px] font-mono uppercase tracking-[0.08em] transition ${
                idx > 0 ? 'border-l border-[#2A2723]' : ''
              } ${
                filter === f
                  ? 'bg-[#C96A3A] text-[#11100E] font-semibold'
                  : 'text-[#9E978C] hover:text-[#F2EFE9]'
              }`}
            >
              {f === 'all' ? 'All' : f.replace('_', ' ')}
            </button>
          ))}
        </div>
      </div>

      {/* Archive Table */}
      <div className="lab-panel overflow-x-auto">
        {shown.length === 0 ? (
          <div className="p-12 text-center text-xs font-mono text-[#8E877D]">
            {query ? `No cases matched "${query}".` : 'No matching investigations stored in the archive.'}
          </div>
        ) : (
          <table className="w-full text-xs">
            <thead>
              <tr className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D] border-b border-[#2A2723] bg-[#13110F]">
                <th className="text-left py-2.5 px-4 font-medium">Case</th>
                <th className="text-left py-2.5 px-3 font-medium">Source Tag</th>
                <th className="text-left py-2.5 px-3 font-medium">Primary AI</th>
                <th className="text-left py-2.5 px-3 font-medium">CASIA Edit</th>
                <th className="text-left py-2.5 px-3 font-medium">Verdict</th>
                <th className="text-left py-2.5 px-3 font-medium">Timestamp</th>
                <th className="text-right py-2.5 px-4 font-medium">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#23201C]">
              {shown.map((h) => (
                <tr key={h.id} className="hover:bg-[#1B1815] transition-colors">
                  <td className="py-3 px-4 flex items-center gap-3">
                    <img
                      src={h.thumbnail_url}
                      alt=""
                      className="w-10 h-10 object-cover border border-[#3C3731] bg-[#0D0C0A] shrink-0"
                    />
                    <div className="min-w-0">
                      <div className="font-medium text-[#F2EFE9] truncate">{h.filename}</div>
                      <div className="font-mono text-[10px] text-[#70695F]">
                        {h.id} · {h.sha256.slice(0, 12)}…
                      </div>
                    </div>
                  </td>
                  <td className="py-3 px-3 font-mono text-[10px] text-[#A39B90]">{h.source_type}</td>
                  <td className="py-3 px-3 font-mono text-[#F2EFE9]">
                    {h.ai_score !== null && h.ai_score !== undefined ? `${(h.ai_score * 100).toFixed(1)}%` : '—'}
                    {h.ai_detector === 'commfor_ai_detector' && (
                      <span className="ml-1.5 text-[9px] text-[#7E776D]">CF384</span>
                    )}
                    {h.ai_detector === 'ai_generated_detector' && (
                      <span className="ml-1.5 text-[9px] text-[#7E776D]">CIFAKE</span>
                    )}
                  </td>
                  <td className="py-3 px-3 font-mono text-[#D7D1C8]">
                    {h.forgery_score !== null ? `${(h.forgery_score * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td className="py-3 px-3">
                    <VerdictBadge verdict={h.final_verdict} />
                  </td>
                  <td className="py-3 px-3 font-mono text-[10.5px] text-[#8E877D]">
                    {new Date(h.created_at).toLocaleString()}
                  </td>
                  <td className="py-3 px-4 text-right whitespace-nowrap">
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        onClick={() => onOpen(h.id)}
                        className="px-3 py-1 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A] text-[11px] text-[#F2EFE9] transition"
                      >
                        Open
                      </button>
                      <button
                        onClick={() => onDelete(h.id)}
                        className="p-1.5 bg-[#1F1514] border border-[#B84F4F]/35 text-[#E09393] hover:border-[#B84F4F] transition"
                        aria-label="Delete case"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="text-[10.5px] font-mono text-[#70695F]">
        Showing {shown.length} of {history.length} persisted records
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

  if (!investigation) {
    return <EmptyInvestigationState moduleName="PDF Investigation Reports" onNavigate={onNavigate} />;
  }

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
    ['01', 'Investigation Identifier'],
    ['02', 'Original Image Fingerprint (SHA-256 + dHash)'],
    ['03', 'Image Metadata & Provenance'],
    ['04', 'AI-Generated Detection Results'],
    ['05', 'Image Manipulation Results'],
    ['06', 'Forensic X-Ray Overlays'],
    ['07', 'PixelDNA 6-Test Results'],
    ['08', 'Cross-Examination Stability Log'],
    ['09', 'Evidence DNA Graph Summary'],
    ['10', 'Counterfactual Investigation Findings'],
    ['11', 'Supporting & Contradictory Evidence'],
    ['12', 'Uncertainty Shield Assessment'],
    ['13', 'Methodological Limitations'],
    ['14', 'Final Assessment & Reasoning'],
  ];

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Reporting Desk · 14-Section Dossier"
        title="PDF Reports"
        subtitle="Compile and download a formal 14-section PDF dossier or structured JSON archive generated directly from stored SQLite investigation records."
        action={
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => handleExport('pdf')}
              disabled={busy !== null}
              className="px-4 py-2.5 bg-[#C96A3A] hover:bg-[#D87A4A] text-[11px] font-mono font-semibold uppercase tracking-[0.12em] text-[#11100E] inline-flex items-center gap-1.5 disabled:opacity-50 transition"
            >
              {busy === 'pdf' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileText className="w-3.5 h-3.5" />}
              Export PDF
            </button>
            <button
              onClick={() => handleExport('json')}
              disabled={busy !== null}
              className="px-4 py-2.5 bg-[#171512] border border-[#3C3731] hover:border-[#C96A3A] text-[11px] font-mono uppercase tracking-[0.12em] text-[#F2EFE9] inline-flex items-center gap-1.5 disabled:opacity-50 transition"
            >
              {busy === 'json' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileJson className="w-3.5 h-3.5" />}
              Export JSON
            </button>
          </div>
        }
      />

      {error && <InlineAlert tone="error">{error}</InlineAlert>}
      {downloadLink && (
        <div className="bg-[#141815] border border-[#6F9E7E]/45 px-4 py-3 text-xs text-[#9CC7A8] flex flex-wrap items-center justify-between gap-2">
          <span>
            Generated <strong>{downloadLink.format}</strong> dossier for <code className="font-mono">{investigation.id}</code>.
          </span>
          <a href={downloadLink.url} download className="inline-flex items-center gap-1.5 underline font-medium text-[#F2EFE9]">
            <Download className="w-3.5 h-3.5" /> Download again
          </a>
        </div>
      )}

      {/* Editorial Document Desk Sheet */}
      <article className="lab-panel p-6 sm:p-8 space-y-6">
        <header className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-[#2A2723]">
          <div className="space-y-1">
            <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#C96A3A]">
              Dossier Preview · {investigation.id}
            </div>
            <h2 className="font-editorial text-3xl text-[#F2EFE9] leading-tight">
              {investigation.filename}
            </h2>
          </div>
          <VerdictBadge verdict={investigation.final_verdict} large />
        </header>

        <div className="space-y-2">
          <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
            Table of Contents
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 divide-y divide-[#23201C] border-y border-[#2A2723]">
            {sections.map(([num, label]) => (
              <div key={num} className="py-2.5 flex items-baseline gap-3 text-xs">
                <span className="font-mono text-[10.5px] text-[#C96A3A]">{num}</span>
                <span className="text-[#D7D1C8]">{label}</span>
              </div>
            ))}
          </div>
        </div>
      </article>
    </div>
  );
}
