import React, { useState } from 'react';
import { Check, Copy, Fingerprint, Shield } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader, VerdictBadge } from '../components/ShellComponents';
import type { Investigation, PageId } from '../types/forensics';

export function TrustPassportPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  const [copied, setCopied] = useState(false);

  if (!investigation) return <EmptyInvestigationState moduleName="Trust Passport" onNavigate={onNavigate} />;

  const copyHash = () => {
    navigator.clipboard.writeText(investigation.sha256);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const exifEntries = Object.entries(investigation.metadata?.exif || {});

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="DIGITAL INVESTIGATION IDENTITY"
        title="Trust Passport"
        subtitle="Cryptographic fingerprint, ingestion timestamp, container metadata, model versions, and C2PA provenance marker check. Missing provenance NEVER establishes manipulation."
      />

      <div className="glass-panel-glow rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div className="flex items-center gap-3">
            <div className="w-12 h-12 rounded-xl bg-gradient-to-br from-violet-600/40 to-cyan-500/30 border border-cyan-400/30 flex items-center justify-center">
              <Fingerprint className="w-6 h-6 text-cyan-300" />
            </div>
            <div>
              <div className="font-mono text-xs text-cyan-400">{investigation.id}</div>
              <div className="text-lg font-bold text-white">{investigation.filename}</div>
              <div className="text-[11px] text-slate-400">
                Source: <span className="font-mono text-slate-200">{investigation.source_type}</span> • {new Date(investigation.created_at).toLocaleString()}
              </div>
            </div>
          </div>
          <VerdictBadge verdict={investigation.final_verdict} large />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4 space-y-2">
            <div className="text-[10px] font-mono uppercase text-slate-400">SHA-256 Content Fingerprint</div>
            <div className="flex items-center gap-2">
              <code className="font-mono text-[11px] text-emerald-300 break-all flex-1">{investigation.sha256}</code>
              <button onClick={copyHash} className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 shrink-0">
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              </button>
            </div>
            <div className="text-slate-400 font-mono">dHash: {investigation.perceptual_hash || 'N/A'}</div>
            <div className="text-slate-400 font-mono">{investigation.image_format} • {investigation.width}×{investigation.height} px • {investigation.file_size_bytes.toLocaleString()} bytes</div>
          </div>

          <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-4 space-y-2">
            <div className="text-[10px] font-mono uppercase text-slate-400 flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5 text-cyan-400" /> C2PA Provenance Marker Status
            </div>
            <div className="font-mono text-sm font-bold text-amber-300 uppercase">
              {investigation.provenance?.status || 'absent'}
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed">{investigation.provenance?.explanation}</p>
          </div>
        </div>

        <div className="space-y-2">
          <div className="text-xs font-semibold text-white">Model &amp; Module Versions Used</div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            {investigation.detectors.map((d) => (
              <div key={d.detector_name} className="rounded-lg bg-slate-900/70 border border-slate-800 p-3 flex justify-between gap-2">
                <span className="text-slate-300">{d.detector_name}</span>
                <span className="font-mono text-violet-300">{d.model_version}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-2">
          <div className="text-xs font-semibold text-white">Extracted EXIF Metadata ({exifEntries.length} tags)</div>
          {exifEntries.length === 0 ? (
            <div className="rounded-lg bg-slate-900/60 border border-slate-800 p-3 text-xs text-slate-400">
              No EXIF tags found. Social media, messaging platforms, and screenshots routinely strip metadata; this is NOT proof of manipulation.
            </div>
          ) : (
            <div className="max-h-56 overflow-auto rounded-lg border border-slate-800">
              <table className="w-full text-[11px] font-mono">
                <tbody>
                  {exifEntries.map(([k, v]) => (
                    <tr key={k} className="border-b border-slate-800/60">
                      <td className="py-1.5 px-3 text-cyan-300 w-1/3">{k}</td>
                      <td className="py-1.5 px-3 text-slate-300 break-all">{String(v)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
