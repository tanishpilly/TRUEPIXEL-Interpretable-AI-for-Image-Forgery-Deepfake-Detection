import React, { useState } from 'react';
import { Check, Copy, Shield } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader, TruePixelMark, VerdictBadge } from '../components/ShellComponents';
import type { Investigation, PageId } from '../types/forensics';

export function TrustPassportPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  const [copied, setCopied] = useState(false);

  if (!investigation) {
    return <EmptyInvestigationState moduleName="Trust Passport" onNavigate={onNavigate} />;
  }

  const copyHash = () => {
    navigator.clipboard.writeText(investigation.sha256);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const exifEntries = Object.entries(investigation.metadata?.exif || {});

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Intelligence · Evidentiary Identity"
        title="Trust Passport"
        subtitle="Cryptographic digest, ingestion timestamp, container provenance, active detector versions, and EXIF ledger. Missing provenance never establishes manipulation."
      />

      {/* Archival Digital Evidence Certificate */}
      <article className="bg-[#161411] border border-[#3C3731] p-1.5">
        <div className="border border-[#2A2723] bg-[#171512] p-6 sm:p-8 space-y-7">
          {/* Certificate Header */}
          <header className="flex flex-wrap items-start justify-between gap-5 pb-6 border-b border-[#2A2723]">
            <div className="flex items-start gap-4">
              <TruePixelMark size={38} />
              <div className="space-y-1">
                <div className="text-[9.5px] font-mono uppercase tracking-[0.26em] text-[#C96A3A]">
                  Digital Evidence Certificate
                </div>
                <h2 className="font-editorial text-3xl text-[#F2EFE9] leading-none">
                  {investigation.filename}
                </h2>
                <div className="text-[11px] font-mono text-[#8E877D] pt-1">
                  {investigation.id} · {investigation.source_type} ·{' '}
                  {new Date(investigation.created_at).toLocaleString()}
                </div>
              </div>
            </div>
            <VerdictBadge verdict={investigation.final_verdict} large />
          </header>

          {/* Cryptographic Digest & C2PA Seal */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-[#2A2723] border border-[#2A2723]">
            <div className="lg:col-span-7 bg-[#13110F] p-5 space-y-3">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                SHA-256 Content Digest
              </div>
              <div className="flex items-start gap-2.5">
                <code className="font-mono text-[11.5px] text-[#9CC7A8] break-all flex-1 leading-relaxed">
                  {investigation.sha256}
                </code>
                <button
                  onClick={copyHash}
                  className="p-2 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A] text-[#F2EFE9] shrink-0 transition"
                  title="Copy SHA-256 digest"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-[#73A584]" /> : <Copy className="w-3.5 h-3.5" />}
                </button>
              </div>
              <div className="pt-2 border-t border-[#23201C] flex flex-wrap gap-x-6 gap-y-1 text-[10.5px] font-mono text-[#8E877D]">
                <span>dHash: {investigation.perceptual_hash || 'N/A'}</span>
                <span>{investigation.image_format}</span>
                <span>
                  {investigation.width}×{investigation.height} px
                </span>
                <span>{investigation.file_size_bytes.toLocaleString()} bytes</span>
              </div>
            </div>

            <div className="lg:col-span-5 bg-[#13110F] p-5 space-y-2.5">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#9E978C] flex items-center gap-1.5">
                <Shield className="w-3.5 h-3.5 text-[#C96A3A]" /> C2PA Provenance Seal
              </div>
              <div className="font-mono text-base font-semibold text-[#E0BC7A] uppercase tracking-[0.06em]">
                {investigation.provenance?.status || 'absent'}
              </div>
              <p className="text-[11.5px] text-[#9E978C] leading-relaxed">
                {investigation.provenance?.explanation}
              </p>
            </div>
          </div>

          {/* Model Version Registry */}
          <div className="space-y-3">
            <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
              Active Detector Registry
            </div>
            <div className="divide-y divide-[#23201C] border border-[#2A2723] bg-[#13110F] text-xs">
              {investigation.detectors.map((d) => (
                <div key={d.detector_name} className="px-4 py-2.5 flex flex-wrap justify-between gap-2">
                  <span className="text-[#D7D1C8]">{d.detector_name}</span>
                  <span className="font-mono text-[#C96A3A] text-[11px]">{d.model_version}</span>
                </div>
              ))}
            </div>
          </div>

          {/* EXIF Metadata Table */}
          <div className="space-y-3">
            <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
              Container EXIF Metadata ({exifEntries.length} tags)
            </div>
            {exifEntries.length === 0 ? (
              <div className="bg-[#13110F] border border-[#2A2723] px-4 py-3 text-xs text-[#8E877D] leading-relaxed">
                No EXIF tags embedded. Messaging apps, screenshots, and web exports routinely strip metadata; absence of EXIF is not evidence of manipulation.
              </div>
            ) : (
              <div className="max-h-64 overflow-auto border border-[#2A2723] bg-[#13110F]">
                <table className="w-full text-[11px] font-mono">
                  <tbody className="divide-y divide-[#23201C]">
                    {exifEntries.map(([k, v]) => (
                      <tr key={k}>
                        <td className="py-2 px-4 text-[#C96A3A] w-1/3">{k}</td>
                        <td className="py-2 px-4 text-[#D7D1C8] break-all">{String(v)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </article>
    </div>
  );
}
