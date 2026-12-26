import React, { useState } from 'react';
import { Check, Copy, Shield, ShieldAlert, ShieldCheck } from 'lucide-react';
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
  const prov = investigation.provenance || {};
  const provStatus = String(prov.status || 'absent');
  const synthid = prov.synthid || {
    provider: 'Google DeepMind SynthID',
    status: 'unavailable',
    message: 'Verification unavailable for this content or provider.',
  };

  const ProvIcon =
    provStatus === 'valid_signed'
      ? ShieldCheck
      : provStatus === 'invalid_signature'
        ? ShieldAlert
        : Shield;
  const provColor =
    provStatus === 'valid_signed'
      ? 'text-[#9CC7A8]'
      : provStatus === 'invalid_signature'
        ? 'text-[#E09393]'
        : 'text-[#E0BC7A]';

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Intelligence · Cryptographic Identity & Provenance"
        title="Trust Passport"
        subtitle="SHA-256 byte integrity, official c2pa-python Content Credentials signature check, honest SynthID watermark status, active detector versions, and EXIF ledger. File integrity is distinct from content authenticity."
      />

      <article className="bg-[#161411] border border-[#3C3731] p-1.5">
        <div className="border border-[#2A2723] bg-[#171512] p-6 sm:p-8 space-y-7">
          <header className="flex flex-wrap items-start justify-between gap-5 pb-6 border-b border-[#2A2723]">
            <div className="flex items-start gap-4">
              <TruePixelMark size={38} />
              <div className="space-y-1">
                <div className="text-[9.5px] font-mono uppercase tracking-[0.26em] text-[#C96A3A]">
                  Digital Evidence Certificate · V2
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

          {/* Digest + C2PA Verification */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-px bg-[#2A2723] border border-[#2A2723]">
            <div className="lg:col-span-6 bg-[#13110F] p-5 space-y-3">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                SHA-256 Byte Integrity Digest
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
              <div className="text-[10.5px] text-[#8E877D]">
                Confirms exact uploaded bytes from ingestion onward — distinct from whether the content itself is camera-original.
              </div>
              <div className="pt-2 border-t border-[#23201C] flex flex-wrap gap-x-6 gap-y-1 text-[10.5px] font-mono text-[#8E877D]">
                <span>dHash: {investigation.perceptual_hash || 'N/A'}</span>
                <span>{investigation.image_format}</span>
                <span>{investigation.width}×{investigation.height} px</span>
                <span>{investigation.file_size_bytes.toLocaleString()} bytes</span>
              </div>
            </div>

            <div className="lg:col-span-6 bg-[#13110F] p-5 space-y-2.5">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#9E978C] flex items-center gap-1.5">
                <ProvIcon className={`w-3.5 h-3.5 ${provColor}`} /> C2PA Content Credentials
              </div>
              <div className={`font-mono text-base font-semibold uppercase tracking-[0.06em] ${provColor}`}>
                {provStatus.replace(/_/g, ' ')}
              </div>
              <p className="text-[11.5px] text-[#A39B90] leading-relaxed">{prov.explanation}</p>
              <div className="pt-2 border-t border-[#23201C] text-[10.5px] font-mono text-[#8E877D] space-y-0.5">
                <div>Verifier: <span className="text-[#D7D1C8]">{prov.c2pa_cryptographic_verification || 'marker_scan'}</span></div>
                {prov.validation_state && <div>Validation state: <span className="text-[#D7D1C8]">{prov.validation_state}</span></div>}
                {prov.claim_generator && <div>Claim generator: <span className="text-[#F2EFE9]">{prov.claim_generator}</span></div>}
                {prov.signer && <div>Signer: <span className="text-[#F2EFE9]">{prov.signer}</span></div>}
                {Array.isArray(prov.trust_warnings) && prov.trust_warnings.length > 0 && (
                  <div className="text-[#E0BC7A]">Trust warnings: {prov.trust_warnings.length}</div>
                )}
                {Array.isArray(prov.validation_errors) && prov.validation_errors.length > 0 && (
                  <div className="text-[#E09393]">Validation errors: {prov.validation_errors.length}</div>
                )}
              </div>
            </div>
          </div>

          {/* SynthID Watermark Status */}
          <div className="bg-[#13110F] border border-[#2A2723] p-4 flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.18em] text-[#9E978C]">
                AI Watermark Check · {synthid.provider}
              </div>
              <div className="text-xs font-medium text-[#E0BC7A]">{synthid.message}</div>
              {synthid.detail && <div className="text-[11px] text-[#8E877D]">{synthid.detail}</div>}
            </div>
            <span className="font-mono text-[9.5px] px-2 py-0.5 border border-[#3C3731] text-[#9E978C] uppercase">
              UNAVAILABLE
            </span>
          </div>

          {/* Multi-Signal Candidate Localization Summary */}
          {investigation.localization && (
            <div className="space-y-2">
              <div className="text-[10px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
                Manipulation Localization Status ({investigation.localization.region_count} candidate region(s))
              </div>
              <div className="bg-[#13110F] border border-[#2A2723] p-3.5 text-[11.5px] text-[#A39B90]">
                {investigation.localization.supervised_segmentation_note}
              </div>
            </div>
          )}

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
