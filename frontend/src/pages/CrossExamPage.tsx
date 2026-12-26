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
import { EmptyInvestigationState, SectionHeader, StatCard } from '../components/ShellComponents';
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

  if (!investigation) return <EmptyInvestigationState moduleName="Cross-Examination Lab" onNavigate={onNavigate} />;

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
        eyebrow="FLAGSHIP INNOVATION 1 • PREDICTION ROBUSTNESS"
        title="PixelDNA Cross-Examination Lab"
        subtitle="Challenges the detector's first prediction with 9 controlled transformations (JPEG Q85/65/45, resize 75%/50%, blur σ0.8/1.5, center crop 90%/80%) and computes a reproducible stability metric."
        action={
          <button
            onClick={handleRun}
            disabled={running}
            className="px-4 py-2 rounded-lg bg-gradient-to-r from-violet-600 to-cyan-500 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50 inline-flex items-center gap-1.5"
          >
            {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
            {running ? 'Running 9 Perturbations…' : latest ? 'Re-run Cross-Examination' : 'Run Cross-Examination'}
          </button>
        }
      />

      {error && (
        <div className="rounded-xl bg-rose-500/15 border border-rose-500/35 px-4 py-3 text-sm text-rose-200">{error}</div>
      )}

      {!latest ? (
        <div className="glass-panel rounded-2xl p-10 text-center space-y-3">
          <Activity className="w-10 h-10 text-violet-300 mx-auto" />
          <h2 className="text-base font-semibold text-white">Ready to Challenge the Baseline Prediction</h2>
          <p className="text-xs text-slate-400 max-w-lg mx-auto">
            Click <strong>Run Cross-Examination</strong> to create temporary transformed copies, re-run the CASIA 2.0 ForgeryDetector + Grad-CAM, and measure classification stability vs attention-map stability.
          </p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
            <StatCard
              label="Stability Score"
              value={latest.stability_score.toFixed(3)}
              sub={`Formula: 0.6·cons + 0.4·(1-Δp/0.5)`}
              accent={latest.stability_score >= 0.8 ? 'emerald' : latest.stability_score >= 0.6 ? 'amber' : 'rose'}
            />
            <StatCard
              label="Label Consistency"
              value={`${(latest.consistency_rate * 100).toFixed(1)}%`}
              sub={`${latest.prediction_flips} flip(s) vs baseline`}
              accent={latest.prediction_flips === 0 ? 'emerald' : 'amber'}
            />
            <StatCard
              label="Mean |Δ Prob|"
              value={latest.mean_abs_delta.toFixed(3)}
              sub={`Max |Δp|: ${latest.max_abs_delta.toFixed(3)}`}
              accent="cyan"
            />
            <StatCard
              label="CAM Loc. Stability"
              value={latest.localization_stability !== null ? latest.localization_stability.toFixed(3) : 'N/A'}
              sub="Mean cosine sim (aligned)"
              accent="violet"
            />
            <StatCard
              label="Baseline Score"
              value={`${(latest.baseline_prob * 100).toFixed(1)}%`}
              sub={`Label: ${latest.baseline_label}`}
              accent="cyan"
            />
          </div>

          <div className="glass-panel rounded-2xl p-5">
            <div className="text-sm font-semibold text-white mb-1">Tampered Probability Across Controlled Transformations</div>
            <p className="text-xs text-slate-400 mb-4">{latest.summary}</p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 16, left: -12, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="name" tick={{ fill: '#94A3B8', fontSize: 10 }} angle={-18} textAnchor="end" />
                  <YAxis domain={[0, 100]} tick={{ fill: '#94A3B8', fontSize: 11 }} />
                  <Tooltip contentStyle={{ background: '#0F172A', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }} />
                  <ReferenceLine y={50} stroke="#F59E0B" strokeDasharray="4 4" label={{ value: 'Decision 50%', fill: '#F59E0B', fontSize: 10 }} />
                  <ReferenceLine y={+(latest.baseline_prob * 100).toFixed(1)} stroke="#06B6D4" strokeDasharray="3 3" />
                  <Bar dataKey="prob" name="Tampered %" radius={[5, 5, 0, 0]}>
                    {chartData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.consistent ? '#10B981' : '#F43F5E'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-panel rounded-2xl p-5 overflow-x-auto">
            <h3 className="text-sm font-semibold text-white mb-3">Transformation Stability Log</h3>
            <table className="w-full text-xs">
              <thead>
                <tr className="text-slate-400 border-b border-slate-800">
                  <th className="text-left py-2">Transformation</th>
                  <th className="text-left py-2">Predicted</th>
                  <th className="text-left py-2">Score</th>
                  <th className="text-left py-2">Δ Prob</th>
                  <th className="text-left py-2">Status</th>
                  <th className="text-left py-2">CAM Sim</th>
                  <th className="text-left py-2">Limitation</th>
                </tr>
              </thead>
              <tbody>
                {latest.transforms.map((t) => (
                  <tr key={t.id} className="border-b border-slate-800/50">
                    <td className="py-2 text-slate-200 font-medium">{t.name}</td>
                    <td className="py-2 font-mono">{t.predicted_label || t.status}</td>
                    <td className="py-2 font-mono text-cyan-300">{t.prob !== undefined ? `${(t.prob * 100).toFixed(1)}%` : '—'}</td>
                    <td className="py-2 font-mono text-slate-300">{t.delta_prob !== undefined ? `${t.delta_prob >= 0 ? '+' : ''}${(t.delta_prob * 100).toFixed(1)}%` : '—'}</td>
                    <td className="py-2">
                      <span className={`px-2 py-0.5 rounded-full text-[10px] font-mono ${t.consistent_with_baseline ? 'bg-emerald-500/15 text-emerald-300' : 'bg-rose-500/15 text-rose-300'}`}>
                        {t.consistent_with_baseline ? 'STABLE' : 'FLIPPED'}
                      </span>
                    </td>
                    <td className="py-2 font-mono text-violet-300">{t.heatmap_cosine_similarity !== null && t.heatmap_cosine_similarity !== undefined ? t.heatmap_cosine_similarity.toFixed(3) : 'N/A'}</td>
                    <td className="py-2 text-slate-400 max-w-xs">{t.limitation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="mt-4 pt-3 border-t border-slate-800 text-[11px] text-amber-200/80 space-y-1">
              {latest.limitations.map((l, i) => (
                <div key={i}>• {l}</div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
