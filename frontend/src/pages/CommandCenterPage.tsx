import React from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  Cpu,
  Database,
  FileSearch,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { VerdictBadge } from '../components/ShellComponents';
import type { HistorySummary, PageId } from '../types/forensics';

export function CommandCenterPage({
  modelsStatus,
  datasetsStatus,
  history,
  onNavigate,
  onOpenInvestigation,
  onRefresh,
}: {
  modelsStatus: any;
  datasetsStatus: any;
  history: HistorySummary[];
  onNavigate: (p: PageId) => void;
  onOpenInvestigation: (id: string) => void;
  onRefresh: () => void;
}) {
  const commfor = modelsStatus?.commfor_ai_detector;
  const forg = modelsStatus?.forgery_detector;
  const aigen = modelsStatus?.ai_generated_detector;
  const casia = datasetsStatus?.report?.datasets?.casia2;
  const gen = datasetsStatus?.report?.datasets?.genimage;
  const cifakeInsp = datasetsStatus?.cifake_inspection;
  const cifakeM = datasetsStatus?.cifake_metrics?.test_metrics;
  const loc = datasetsStatus?.localization_audit;
  const testM = forg?.metrics_summary;
  const accVal = testM?.accuracy;
  const f1Val = testM?.f1_tampered ?? testM?.f1;
  const precVal = testM?.precision_tampered ?? testM?.precision;
  const recVal = testM?.recall_tampered ?? testM?.recall;
  const aucVal = testM?.roc_auc;
  const splicingRecall = testM?.splicing_Tp_D?.recall;
  const copyMoveRecall = testM?.copy_move_Tp_S?.recall;

  const metricChart = testM
    ? [
        { metric: 'Accuracy', value: accVal !== undefined ? +(accVal * 100).toFixed(2) : 0, display: accVal !== undefined ? `${(accVal * 100).toFixed(2)}%` : '—' },
        { metric: 'F1 (Tp)', value: f1Val !== undefined ? +(f1Val * 100).toFixed(2) : 0, display: f1Val !== undefined ? `${(f1Val * 100).toFixed(2)}%` : '—' },
        { metric: 'ROC-AUC', value: aucVal !== undefined ? +(aucVal * 100).toFixed(2) : 0, display: aucVal !== undefined ? aucVal.toFixed(4) : '—' },
        { metric: 'Splicing Rec.', value: splicingRecall !== undefined ? +(splicingRecall * 100).toFixed(2) : 0, display: splicingRecall !== undefined ? `${(splicingRecall * 100).toFixed(2)}%` : '—' },
        { metric: 'Copy-Move Rec.', value: copyMoveRecall !== undefined ? +(copyMoveRecall * 100).toFixed(2) : 0, display: copyMoveRecall !== undefined ? `${(copyMoveRecall * 100).toFixed(2)}%` : '—' },
      ]
    : [];

  const cm = testM?.confusion_matrix;

  return (
    <div className="space-y-8">
      {/* Editorial Dossier Masthead */}
      <header className="pb-6 border-b border-[#2A2723] flex flex-col lg:flex-row lg:items-end justify-between gap-6">
        <div className="space-y-2 max-w-3xl">
          <div className="inline-flex items-center gap-2 text-[10px] font-mono uppercase tracking-[0.24em] text-[#C96A3A]">
            <span className="w-5 h-px bg-[#C96A3A]" />
            <span>Laboratory Overview · System Register</span>
          </div>
          <h1 className="font-editorial text-4xl sm:text-5xl text-[#F2EFE9] tracking-[-0.01em] leading-[1.02]">
            Command Center
          </h1>
          <p className="text-[13.5px] text-[#A39B90] leading-relaxed">
            Don&apos;t just detect — investigate, verify, and explain. Live operational register for independent detection models, audited datasets, and archived forensic cases.
          </p>
        </div>

        <div className="flex flex-wrap gap-2.5 shrink-0">
          <button
            onClick={onRefresh}
            className="px-3.5 py-2.5 bg-[#171512] border border-[#2A2723] hover:border-[#3C3731] text-xs text-[#D7D1C8] hover:text-[#F2EFE9] inline-flex items-center gap-1.5 transition"
          >
            <RefreshCw className="w-3.5 h-3.5 text-[#9E978C]" /> Refresh Register
          </button>
          <button
            onClick={() => onNavigate('scanner')}
            className="px-4 py-2.5 bg-[#C96A3A] hover:bg-[#D87A4A] text-xs font-semibold text-[#11100E] uppercase tracking-[0.12em] font-mono inline-flex items-center gap-1.5 transition"
          >
            <FileSearch className="w-3.5 h-3.5" /> New Scan
          </button>
        </div>
      </header>

      {/* Hairline-divided KPI Ledger Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-px bg-[#2A2723] border border-[#2A2723]">
        <div className="bg-[#171512] p-5 flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">
            <span>CASIA V2 Forgery</span>
            <Cpu className="w-3.5 h-3.5 text-[#70695F]" />
          </div>
          <div>
            <div className={`text-2xl font-mono font-semibold ${forg?.loaded ? 'text-[#9CC7A8]' : 'text-[#E0BC7A]'}`}>
              {forg?.loaded ? (accVal !== undefined ? `${(accVal * 100).toFixed(2)}% Acc` : 'Loaded') : 'Offline'}
            </div>
            <div className="text-[10.5px] text-[#A39B90] mt-1 font-mono truncate">
              {forg?.loaded
                ? `F1 ${f1Val !== undefined ? `${(f1Val * 100).toFixed(2)}%` : '—'} · AUC ${aucVal !== undefined ? aucVal.toFixed(4) : '—'}`
                : 'Missing checkpoint'}
            </div>
            {forg?.loaded && (
              <div className="text-[9.5px] text-[#70695F] mt-0.5 font-mono truncate">
                {forg.architecture?.toUpperCase()} · {forg.model_version}
              </div>
            )}
          </div>
        </div>

        <div className="bg-[#171512] p-5 flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">
            <span>CommFor-384 Primary</span>
            <Sparkles className="w-3.5 h-3.5 text-[#C96A3A]" />
          </div>
          <div>
            <div className={`text-2xl font-mono font-semibold ${commfor?.loaded ? 'text-[#F2EFE9]' : 'text-[#E0BC7A]'}`}>
              {commfor?.loaded ? '96.8% AUC' : 'Offline'}
            </div>
            <div className="text-[10.5px] text-[#7E776D] mt-1 font-mono truncate">
              {commfor?.loaded ? `AIGIBench n=98 · ViT-S/16` : 'candidate_models/commfor'}
            </div>
          </div>
        </div>

        <div className="bg-[#171512] p-5 flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">
            <span>CIFAKE Reference</span>
            <Sparkles className="w-3.5 h-3.5 text-[#70695F]" />
          </div>
          <div>
            <div className={`text-2xl font-mono font-semibold ${aigen?.loaded ? 'text-[#F2EFE9]' : 'text-[#E0BC7A]'}`}>
              {aigen?.loaded ? (cifakeM ? `${(cifakeM.f1_ai_generated * 100).toFixed(1)}% F1` : 'Loaded') : 'Offline'}
            </div>
            <div className="text-[10.5px] text-[#7E776D] mt-1 font-mono truncate">
              {aigen?.loaded ? 'Native 32×32 domain only' : 'Run train_cifake_aigen.py'}
            </div>
          </div>
        </div>

        <div className="bg-[#171512] p-5 flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">
            <span>CASIA Verified</span>
            <Database className="w-3.5 h-3.5 text-[#70695F]" />
          </div>
          <div>
            <div className="text-2xl font-mono font-semibold text-[#F2EFE9]">
              {casia?.audit
                ? `${(casia.audit.authentic.valid_images + casia.audit.tampered.valid_images).toLocaleString()}`
                : '—'}
            </div>
            <div className="text-[10.5px] text-[#7E776D] mt-1 font-mono truncate">
              {casia?.audit
                ? `Au ${casia.audit.authentic.valid_images.toLocaleString()} · Tp ${casia.audit.tampered.valid_images.toLocaleString()}`
                : 'Run dataset audit'}
            </div>
          </div>
        </div>

        <div className="bg-[#171512] p-5 flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">
            <span>Archived Cases</span>
            <Activity className="w-3.5 h-3.5 text-[#70695F]" />
          </div>
          <div>
            <div className="text-2xl font-mono font-semibold text-[#F2EFE9]">{history.length}</div>
            <div className="text-[10.5px] text-[#7E776D] mt-1 font-mono truncate">SQLite persistent store</div>
          </div>
        </div>
      </div>

      {/* Main Split: Model Metrics + Dataset Integrity Ledger */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-8 lab-panel p-6 flex flex-col justify-between gap-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#C96A3A]">
                Benchmark Evaluation
              </div>
              <h2 className="text-base font-semibold text-[#F2EFE9] mt-1">
                CASIA 2.0 Held-Out Test Metrics (Format-Neutral JPEG Q=92)
              </h2>
              <p className="text-xs text-[#8E877D] mt-0.5">
                Strict source-grouped split (0 host/donor overlap) with forensic-safe augmentation and validation-only temperature scaling.
              </p>
            </div>
            {testM && (
              <span className="text-[10px] font-mono px-2.5 py-1 border border-[#6F9E7E]/40 bg-[#5E8F6E]/10 text-[#9CC7A8]">
                n = {testM.sample_count}
              </span>
            )}
          </div>

          {testM ? (
            <div className="space-y-4">
              {/* Exact labelled test metric readout strip */}
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-px bg-[#2A2723] border border-[#2A2723] font-mono">
                <div className="bg-[#13110F] px-3 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.12em] text-[#7E776D]">Accuracy</div>
                  <div className="text-sm font-semibold text-[#9CC7A8] mt-0.5">
                    {accVal !== undefined ? `${(accVal * 100).toFixed(2)}%` : '—'}
                  </div>
                </div>
                <div className="bg-[#13110F] px-3 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.12em] text-[#7E776D]">F1 (Tampered)</div>
                  <div className="text-sm font-semibold text-[#F2EFE9] mt-0.5">
                    {f1Val !== undefined ? `${(f1Val * 100).toFixed(2)}%` : '—'}
                  </div>
                </div>
                <div className="bg-[#13110F] px-3 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.12em] text-[#7E776D]">ROC-AUC</div>
                  <div className="text-sm font-semibold text-[#F2EFE9] mt-0.5">
                    {aucVal !== undefined ? aucVal.toFixed(4) : '—'}
                  </div>
                </div>
                <div className="bg-[#13110F] px-3 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.12em] text-[#7E776D]">Splicing Rec. (Tp_D)</div>
                  <div className="text-sm font-semibold text-[#F2EFE9] mt-0.5">
                    {splicingRecall !== undefined ? `${(splicingRecall * 100).toFixed(2)}%` : '—'}
                  </div>
                </div>
                <div className="bg-[#13110F] px-3 py-2.5">
                  <div className="text-[9px] uppercase tracking-[0.12em] text-[#7E776D]">Copy-Move Rec. (Tp_S)</div>
                  <div className="text-sm font-semibold text-[#F2EFE9] mt-0.5">
                    {copyMoveRecall !== undefined ? `${(copyMoveRecall * 100).toFixed(2)}%` : '—'}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-5 gap-6 items-center">
                <div className="md:col-span-3 h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricChart} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="2 3" stroke="#2A2723" vertical={false} />
                      <XAxis dataKey="metric" tick={{ fill: '#9E978C', fontSize: 10 }} axisLine={{ stroke: '#2A2723' }} tickLine={false} />
                      <YAxis domain={[0, 100]} tick={{ fill: '#70695F', fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip
                        cursor={{ fill: 'rgba(201,106,58,0.08)' }}
                        contentStyle={{
                          background: '#171512',
                          border: '1px solid #3C3731',
                          borderRadius: '2px',
                          fontSize: 11.5,
                          color: '#F2EFE9',
                        }}
                        formatter={(_v: any, _name: any, item: any) => [item?.payload?.display ?? `${_v}%`, item?.payload?.metric ?? 'Metric']}
                      />
                      <Bar dataKey="value" fill="#C96A3A" radius={[1, 1, 0, 0]} maxBarSize={38} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                {cm && (
                  <div className="md:col-span-2 space-y-2.5">
                    <div className="text-[10px] font-mono uppercase tracking-[0.16em] text-[#9E978C]">
                      Confusion Matrix
                    </div>
                    <div className="grid grid-cols-3 gap-px bg-[#2A2723] border border-[#2A2723] text-center text-xs font-mono">
                      <div className="bg-[#13110F] py-2" />
                      <div className="bg-[#13110F] py-2 text-[10px] text-[#9E978C]">Pred Au</div>
                      <div className="bg-[#13110F] py-2 text-[10px] text-[#9E978C]">Pred Tp</div>
                      <div className="bg-[#13110F] flex items-center justify-end pr-2 text-[10px] text-[#9E978C]">
                        True Au
                      </div>
                      <div className="bg-[#18211B] py-4 text-[#9CC7A8] font-semibold text-sm">{cm[0][0]}</div>
                      <div className="bg-[#211615] py-4 text-[#E09393] text-sm">{cm[0][1]}</div>
                      <div className="bg-[#13110F] flex items-center justify-end pr-2 text-[10px] text-[#9E978C]">
                        True Tp
                      </div>
                      <div className="bg-[#211615] py-4 text-[#E09393] text-sm">{cm[1][0]}</div>
                      <div className="bg-[#18211B] py-4 text-[#9CC7A8] font-semibold text-sm">{cm[1][1]}</div>
                    </div>
                    <div className="text-[10px] font-mono text-[#7E776D] pt-0.5">
                      Prec (Tp): {precVal !== undefined ? `${(precVal * 100).toFixed(2)}%` : '—'} · Rec (Tp):{' '}
                      {recVal !== undefined ? `${(recVal * 100).toFixed(2)}%` : '—'}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="py-12 text-center text-xs text-[#8E877D] font-mono">
              No completed evaluation metrics loaded yet. Click Refresh Register once available.
            </div>
          )}

          {loc && (
            <div className="pt-4 border-t border-[#2A2723] flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-[11px] font-mono">
              <div className="text-[#A39B90]">
                <span className="text-[#C96A3A] mr-2">LOCALIZATION AUDIT</span>
                Grad-CAM vs {loc.evaluated_tampered_samples} GT masks → IoU{' '}
                <strong className="text-[#F2EFE9]">{loc.mean_iou}</strong> · Dice{' '}
                <strong className="text-[#F2EFE9]">{loc.mean_dice}</strong> · Pointing-Game{' '}
                <strong className="text-[#F2EFE9]">{(loc.pointing_game_hit_rate * 100).toFixed(1)}%</strong>
              </div>
              <span className="text-[10px] text-[#E0BC7A] shrink-0">Attention ≠ Pixel Proof</span>
            </div>
          )}
        </div>

        {/* Verified Dataset Integrity Ledger */}
        <div className="lg:col-span-4 lab-panel p-6 flex flex-col justify-between gap-4">
          <div className="border-b border-[#2A2723] pb-3">
            <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
              Provenance Ledger
            </div>
            <h2 className="text-base font-semibold text-[#F2EFE9] mt-1">Dataset Archives</h2>
          </div>

          <div className="divide-y divide-[#23201C] flex-1">
            <div className="py-3.5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#F2EFE9]">
                  <CheckCircle2 className="w-3.5 h-3.5 text-[#73A584]" /> CASIA 2.0
                </span>
                <code className="font-mono text-[9.5px] text-[#9CC7A8]">archive (5).zip</code>
              </div>
              <p className="text-[11px] text-[#8E877D] leading-relaxed">
                CRC-verified &amp; extracted safely (17,740 entries, 0 corrupt images).
                {casia?.audit && (
                  <>
                    {' '}
                    Splicing Tp_D: {casia.audit.tampered_type_breakdown?.splicing_Tp_D}, Copy-Move Tp_S:{' '}
                    {casia.audit.tampered_type_breakdown?.copy_move_Tp_S}.
                  </>
                )}
              </p>
            </div>

            <div className="py-3.5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#F2EFE9]">
                  <CheckCircle2 className="w-3.5 h-3.5 text-[#73A584]" /> CIFAKE
                </span>
                <code className="font-mono text-[9.5px] text-[#9CC7A8]">archive (6).zip</code>
              </div>
              <p className="text-[11px] text-[#8E877D] leading-relaxed">
                {cifakeInsp?.class_balance
                  ? `CRC-verified 32×32 dataset: Train ${cifakeInsp.class_balance.train_total.toLocaleString()} · Test ${cifakeInsp.class_balance.test_total.toLocaleString()}. Caveat: 32×32 SD v1.4 domain only.`
                  : 'Verified 32×32 real vs SD v1.4 reference dataset.'}
              </p>
            </div>

            <div className="py-3.5 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#F2EFE9]">
                  <AlertTriangle className="w-3.5 h-3.5 text-[#C99646]" /> GenImage
                </span>
                <code className="font-mono text-[9.5px] text-[#E0BC7A]">glide-009.z01</code>
              </div>
              <p className="text-[11px] text-[#8E877D] leading-relaxed">
                {gen?.notes ||
                  'Incomplete spanned ZIP segment (.z01 only, missing central directory). Preserved untouched and skipped.'}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Editorial Recent Case Register */}
      <div className="space-y-3">
        <div className="flex items-baseline justify-between border-b border-[#2A2723] pb-2.5">
          <div>
            <div className="text-[9.5px] font-mono uppercase tracking-[0.2em] text-[#9E978C]">
              Active Dossier
            </div>
            <h2 className="text-base font-semibold text-[#F2EFE9] mt-0.5">Recent Investigations</h2>
          </div>
          <button
            onClick={() => onNavigate('history')}
            className="text-[11px] font-mono text-[#C96A3A] hover:underline uppercase tracking-[0.12em]"
          >
            View Archive →
          </button>
        </div>

        {history.length === 0 ? (
          <div className="lab-panel py-10 text-center text-xs text-[#8E877D]">
            No investigations archived yet. Analyze a specimen in the{' '}
            <button onClick={() => onNavigate('scanner')} className="text-[#C96A3A] underline">
              Image Scanner
            </button>
            .
          </div>
        ) : (
          <div className="lab-panel overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D] border-b border-[#2A2723] bg-[#13110F]">
                  <th className="text-left py-2.5 px-4 font-medium">Specimen</th>
                  <th className="text-left py-2.5 px-3 font-medium">Source</th>
                  <th className="text-left py-2.5 px-3 font-medium">CASIA P(tp)</th>
                  <th className="text-left py-2.5 px-3 font-medium">Verdict</th>
                  <th className="text-left py-2.5 px-3 font-medium">Probes</th>
                  <th className="text-right py-2.5 px-4 font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#23201C]">
                {history.slice(0, 6).map((h) => (
                  <tr key={h.id} className="hover:bg-[#1B1815] transition-colors">
                    <td className="py-2.5 px-4 flex items-center gap-3">
                      <img
                        src={h.thumbnail_url}
                        alt=""
                        className="w-9 h-9 object-cover border border-[#3C3731] bg-[#0D0C0A] shrink-0"
                      />
                      <div className="min-w-0">
                        <div className="font-medium text-[#F2EFE9] truncate">{h.filename}</div>
                        <div className="font-mono text-[10px] text-[#70695F]">
                          {h.id} · {h.width}×{h.height}
                        </div>
                      </div>
                    </td>
                    <td className="py-2.5 px-3 font-mono text-[10px] text-[#A39B90]">{h.source_type}</td>
                    <td className="py-2.5 px-3 font-mono text-[#D7D1C8]">
                      {h.forgery_score !== null ? `${(h.forgery_score * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2.5 px-3">
                      <VerdictBadge verdict={h.final_verdict} />
                    </td>
                    <td className="py-2.5 px-3 text-[#8E877D] font-mono text-[10.5px]">
                      CE:{h.cross_exam_count} · CF:{h.counterfactual_count}
                    </td>
                    <td className="py-2.5 px-4 text-right">
                      <button
                        onClick={() => onOpenInvestigation(h.id)}
                        className="px-3 py-1 bg-[#1E1B18] border border-[#3C3731] hover:border-[#C96A3A] text-[11px] text-[#F2EFE9] transition"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Architectural Lab Module Index */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-px bg-[#2A2723] border border-[#2A2723]">
        {[
          { id: 'crossexam' as PageId, num: '01', title: 'Cross-Examination Lab', desc: 'Challenge predictions under 9 JPEG, resize, blur & crop perturbations.' },
          { id: 'graph' as PageId, num: '02', title: 'Evidence DNA Graph', desc: 'Interactive DAG linking every verdict directly to backend evidence.' },
          { id: 'counterfactual' as PageId, num: '03', title: 'Counterfactual Probe', desc: 'Mask any region and compare 4 ablation strategies live.' },
          { id: 'sandbox' as PageId, num: '04', title: 'Manipulation Sandbox', desc: 'Synthesize clone, splice, inpaint or compression edits for live testing.' },
        ].map((card) => (
          <button
            key={card.id}
            onClick={() => onNavigate(card.id)}
            className="bg-[#171512] hover:bg-[#1E1B18] p-5 text-left transition group flex flex-col justify-between gap-3"
          >
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] text-[#C96A3A] tracking-[0.16em]">MODULE {card.num}</span>
              <ArrowUpRight className="w-3.5 h-3.5 text-[#70695F] group-hover:text-[#C96A3A] transition" />
            </div>
            <div>
              <div className="text-[13.5px] font-semibold text-[#F2EFE9]">{card.title}</div>
              <div className="text-[11.5px] text-[#8E877D] mt-1 leading-snug">{card.desc}</div>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
