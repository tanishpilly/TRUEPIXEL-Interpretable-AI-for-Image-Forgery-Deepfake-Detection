import React, { useState } from 'react';
import { Activity, Loader2, Play } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EmptyInvestigationState, InlineAlert, SectionHeader } from '../components/ShellComponents';
import { api } from '../services/api';
import type { Investigation, PageId } from '../types/forensics';

export function CrossExamPage({
  investigation,
  onUpdated,
  onNavigate,
}: {
  investigation: Investigation | null;
  onUpdated: (inv: Investigation) => void;
  onNavigate: (p: PageId) => void;
}) {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!investigation) {
    return <EmptyInvestigationState moduleName="Cross-Examination Lab" onNavigate={onNavigate} />;
  }

  const latest = investigation.cross_exams?.[investigation.cross_exams.length - 1] || null;

  const handleRun = async () => {
    setError(null);
    setRunning(true);
    try {
      const res = await api.runCrossExam(investigation.id, 'forgery_detector');
      onUpdated(res.investigation);
    } catch (e: any) {
      setError(e.message || 'Cross-Examination failed.');
    } finally {
      setRunning(false);
    }
  };

  const chartData = (latest?.transforms || [])
    .filter((t) => t.status === 'completed')
    .map((t) => ({
      name: t.id.replace('_', ' ').toUpperCase(),
      prob: +((t.prob || 0) * 100).toFixed(1),
      delta: +((t.delta_prob || 0) * 100).toFixed(1),
      consistent: t.consistent_with_baseline,
    }));

  return (
    <div className="space-y-6">
      <SectionHeader
        eyebrow="Robustness Experiment · 9 Perturbations"
        title="Cross-Examination Lab"
        subtitle="Challenges the detector prediction under 9 controlled transformations (JPEG Q85/65/45, resize 75%/50%, blur σ0.8/1.5, center crop 90%/80%) and computes a reproducible stability score."
        action={
          <button
            onClick={handleRun}
            disabled={running}
            className="px-4 py-2.5 bg-[#C96A3A] hover:bg-[#D87A4A] text-xs font-mono font-semibold uppercase tracking-[0.12em] text-[#11100E] disabled:opacity-50 inline-flex items-center gap-1.5 transition"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {running ? 'Running 9 Probes…' : latest ? 'Re-run Experiment' : 'Run Cross-Exam'}
          </button>
        }
      />

      {error && <InlineAlert tone="error">{error}</InlineAlert>}

      {!latest ? (
        <div className="lab-panel p-12 text-center space-y-3 max-w-xl mx-auto">
          <Activity className="w-8 h-8 text-[#C96A3A] mx-auto" />
          <h2 className="text-base font-semibold text-[#F2EFE9]">Ready to Stress-Test the Baseline Prediction</h2>
          <p className="text-xs text-[#9E978C] leading-relaxed">
            Run Cross-Examination to generate temporary transformed copies, re-evaluate CASIA V2 + Grad-CAM, and separate label stability from attention-map stability.
          </p>
        </div>
      ) : (
        <>
          {/* Scientific Equation Banner & Hairline Metric Row */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-px bg-[#2A2723] border border-[#2A2723]">
            <div className="bg-[#171512] p-4 space-y-1">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">Stability Score</div>
              <div
                className={`text-2xl font-mono font-semibold ${
                  latest.stability_score >= 0.8
                    ? 'text-[#9CC7A8]'
                    : latest.stability_score >= 0.6
                      ? 'text-[#E0BC7A]'
                      : 'text-[#E09393]'
                }`}
              >
                {latest.stability_score.toFixed(3)}
              </div>
              <div className="text-[10px] font-mono text-[#70695F]">0.6·cons + 0.4·(1−Δp/0.5)</div>
            </div>
            <div className="bg-[#171512] p-4 space-y-1">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">Label Consistency</div>
              <div className="text-2xl font-mono font-semibold text-[#F2EFE9]">
                {(latest.consistency_rate * 100).toFixed(1)}%
              </div>
              <div className="text-[10px] font-mono text-[#70695F]">{latest.prediction_flips} flip(s) vs baseline</div>
            </div>
            <div className="bg-[#171512] p-4 space-y-1">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">Mean |Δ Prob|</div>
              <div className="text-2xl font-mono font-semibold text-[#F2EFE9]">
                {latest.mean_abs_delta.toFixed(3)}
              </div>
              <div className="text-[10px] font-mono text-[#70695F]">Max |Δp|: {latest.max_abs_delta.toFixed(3)}</div>
            </div>
            <div className="bg-[#171512] p-4 space-y-1">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">CAM Similarity</div>
              <div className="text-2xl font-mono font-semibold text-[#F2EFE9]">
                {latest.localization_stability !== null ? latest.localization_stability.toFixed(3) : 'N/A'}
              </div>
              <div className="text-[10px] font-mono text-[#70695F]">Mean cosine (aligned)</div>
            </div>
            <div className="bg-[#171512] p-4 space-y-1">
              <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#9E978C]">Baseline Score</div>
              <div className="text-2xl font-mono font-semibold text-[#C96A3A]">
                {(latest.baseline_prob * 100).toFixed(1)}%
              </div>
              <div className="text-[10px] font-mono text-[#70695F]">Label: {latest.baseline_label}</div>
            </div>
          </div>

          {/* Chart */}
          <div className="lab-panel p-6 space-y-4">
            <div>
              <h3 className="text-sm font-semibold text-[#F2EFE9]">
                Tampered Probability Across Controlled Transformations
              </h3>
              <p className="text-xs text-[#8E877D] mt-0.5">{latest.summary}</p>
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 16, left: -14, bottom: 22 }}>
                  <CartesianGrid strokeDasharray="2 3" stroke="#2A2723" vertical={false} />
                  <XAxis dataKey="name" tick={{ fill: '#9E978C', fontSize: 10 }} angle={-18} textAnchor="end" axisLine={{ stroke: '#2A2723' }} tickLine={false} />
                  <YAxis domain={[0, 100]} tick={{ fill: '#70695F', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip
                    cursor={{ fill: 'rgba(242,239,233,0.04)' }}
                    contentStyle={{
                      background: '#171512',
                      border: '1px solid #3C3731',
                      borderRadius: '2px',
                      fontSize: 11.5,
                      color: '#F2EFE9',
                    }}
                  />
                  <ReferenceLine y={50} stroke="#C48F3F" strokeDasharray="4 4" label={{ value: 'Decision 50%', fill: '#C48F3F', fontSize: 10 }} />
                  <ReferenceLine y={+(latest.baseline_prob * 100).toFixed(1)} stroke="#C96A3A" strokeDasharray="3 3" />
                  <Bar dataKey="prob" name="Tampered %" radius={[1, 1, 0, 0]} maxBarSize={36}>
                    {chartData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.consistent ? '#6F9E7E' : '#B84F4F'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 9-Row Perturbation Ledger */}
          <div className="lab-panel overflow-x-auto">
            <div className="px-5 py-3.5 border-b border-[#2A2723] bg-[#13110F] flex items-center justify-between">
              <h3 className="text-xs font-mono uppercase tracking-[0.16em] text-[#D7D1C8]">
                Transformation Stability Log
              </h3>
              <span className="text-[10px] font-mono text-[#70695F]">9 perturbations</span>
            </div>
            <table className="w-full text-xs">
              <thead>
                <tr className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#7E776D] border-b border-[#2A2723]">
                  <th className="text-left py-2.5 px-4 font-medium">Transformation</th>
                  <th className="text-left py-2.5 px-3 font-medium">Predicted</th>
                  <th className="text-left py-2.5 px-3 font-medium">Score</th>
                  <th className="text-left py-2.5 px-3 font-medium">Δ Prob</th>
                  <th className="text-left py-2.5 px-3 font-medium">Status</th>
                  <th className="text-left py-2.5 px-3 font-medium">CAM Sim</th>
                  <th className="text-left py-2.5 px-4 font-medium">Limitation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#23201C]">
                {latest.transforms.map((t) => (
                  <tr key={t.id} className="hover:bg-[#1B1815]">
                    <td className="py-2.5 px-4 text-[#F2EFE9] font-medium">{t.name}</td>
                    <td className="py-2.5 px-3 font-mono text-[#D7D1C8]">{t.predicted_label || t.status}</td>
                    <td className="py-2.5 px-3 font-mono text-[#F2EFE9]">
                      {t.prob !== undefined ? `${(t.prob * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-[#A39B90]">
                      {t.delta_prob !== undefined
                        ? `${t.delta_prob >= 0 ? '+' : ''}${(t.delta_prob * 100).toFixed(1)}%`
                        : '—'}
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`px-2 py-0.5 border text-[9.5px] font-mono tracking-[0.08em] ${
                          t.consistent_with_baseline
                            ? 'bg-[#5E8F6E]/12 text-[#9CC7A8] border-[#6F9E7E]/40'
                            : 'bg-[#B84A4A]/14 text-[#E09393] border-[#B84F4F]/45'
                        }`}
                      >
                        {t.consistent_with_baseline ? 'STABLE' : 'FLIPPED'}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 font-mono text-[#C96A3A]">
                      {t.heatmap_cosine_similarity !== null && t.heatmap_cosine_similarity !== undefined
                        ? t.heatmap_cosine_similarity.toFixed(3)
                        : 'N/A'}
                    </td>
                    <td className="py-2.5 px-4 text-[#8E877D] max-w-xs">{t.limitation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="px-5 py-3.5 border-t border-[#2A2723] bg-[#13110F] text-[11px] text-[#E0BC7A]/85 space-y-1">
              {latest.limitations.map((l, i) => (
                <div key={i} className="flex gap-2">
                  <span>—</span>
                  <span>{l}</span>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
