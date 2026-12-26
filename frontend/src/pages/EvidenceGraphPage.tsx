import React, { useState } from 'react';
import { GitBranch, Info } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader } from '../components/ShellComponents';
import type { GraphNode, Investigation, PageId } from '../types/forensics';

const POLARITY_STYLES: Record<string, { stroke: string; badge: string; border: string }> = {
  supporting: { stroke: '#10B981', badge: 'bg-emerald-500/20 text-emerald-300', border: '#10B981' },
  contradictory: { stroke: '#F43F5E', badge: 'bg-rose-500/20 text-rose-300', border: '#F43F5E' },
  warning: { stroke: '#F59E0B', badge: 'bg-amber-500/20 text-amber-300', border: '#F59E0B' },
  neutral: { stroke: '#64748B', badge: 'bg-slate-600/30 text-slate-300', border: '#475569' },
};

export function EvidenceGraphPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  const [selected, setSelected] = useState<GraphNode | null>(null);

  if (!investigation) return <EmptyInvestigationState moduleName="Evidence DNA Graph" onNavigate={onNavigate} />;

  const nodes = investigation.graph?.nodes || [];
  const edges = investigation.graph?.edges || [];
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const activeNode = selected || nodes.find((n) => n.type === 'verdict') || nodes[0] || null;

  const NODE_W = 190;
  const NODE_H = 62;
  const maxY = Math.max(760, ...nodes.map((n) => n.y + 110));

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="FLAGSHIP INNOVATION 2 • TRACEABLE REASONING"
        title="Evidence DNA Graph"
        subtitle="Dynamically generated from actual stored backend results (zero hardcoded relationships). Click any node to inspect its evidence source, polarity, model version, and reliability limitations."
      />

      <div className="flex flex-wrap gap-3 text-[11px] font-mono">
        <span className="inline-flex items-center gap-1.5 text-emerald-300"><span className="w-2.5 h-2.5 rounded-full bg-emerald-500" /> Supporting</span>
        <span className="inline-flex items-center gap-1.5 text-rose-300"><span className="w-2.5 h-2.5 rounded-full bg-rose-500" /> Contradictory</span>
        <span className="inline-flex items-center gap-1.5 text-amber-300"><span className="w-2.5 h-2.5 rounded-full bg-amber-500" /> Warning / Caution</span>
        <span className="inline-flex items-center gap-1.5 text-slate-400"><span className="w-2.5 h-2.5 rounded-full bg-slate-500" /> Neutral / Context</span>
        <span className="text-slate-500 ml-auto">{nodes.length} nodes • {edges.length} edges</span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-4 gap-5">
        <div className="xl:col-span-3 glass-panel rounded-2xl p-3 overflow-auto cyber-grid">
          <svg width={1140} height={maxY} viewBox={`0 0 1140 ${maxY}`} className="min-w-[920px]">
            <defs>
              <marker id="arr-supporting" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#10B981" />
              </marker>
              <marker id="arr-contradictory" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#F43F5E" />
              </marker>
              <marker id="arr-warning" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#F59E0B" />
              </marker>
              <marker id="arr-neutral" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#64748B" />
              </marker>
            </defs>

            {edges.map((e) => {
              const s = nodeMap.get(e.source);
              const t = nodeMap.get(e.target);
              if (!s || !t) return null;
              const x1 = s.x + NODE_W;
              const y1 = s.y + NODE_H / 2;
              const x2 = t.x;
              const y2 = t.y + NODE_H / 2;
              const mx = (x1 + x2) / 2;
              const st = POLARITY_STYLES[e.polarity] || POLARITY_STYLES.neutral;
              const mKey = ['supporting', 'contradictory', 'warning', 'neutral'].includes(e.polarity) ? e.polarity : 'neutral';
              return (
                <g key={e.id}>
                  <path
                    d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                    fill="none"
                    stroke={st.stroke}
                    strokeOpacity={0.65}
                    strokeWidth={1.8}
                    markerEnd={`url(#arr-${mKey})`}
                  />
                </g>
              );
            })}

            {nodes.map((n) => {
              const st = POLARITY_STYLES[n.data.polarity] || POLARITY_STYLES.neutral;
              const isSel = activeNode?.id === n.id;
              return (
                <g
                  key={n.id}
                  transform={`translate(${n.x}, ${n.y})`}
                  onClick={() => setSelected(n)}
                  className="cursor-pointer"
                >
                  <rect
                    width={NODE_W}
                    height={NODE_H}
                    rx={12}
                    fill={isSel ? '#1E1B3A' : '#0E111B'}
                    stroke={isSel ? '#06B6D4' : st.border}
                    strokeWidth={isSel ? 2.5 : 1.5}
                  />
                  <text x={12} y={20} fill="#94A3B8" fontSize={9} fontFamily="JetBrains Mono, monospace">
                    {n.type.toUpperCase()}
                  </text>
                  <text x={12} y={37} fill="#F8FAFC" fontSize={11.5} fontWeight={600}>
                    {n.label.length > 23 ? `${n.label.slice(0, 22)}…` : n.label}
                  </text>
                  <text x={12} y={52} fill={st.stroke} fontSize={9.5} fontFamily="JetBrains Mono, monospace">
                    {n.data.detection_result.length > 27 ? `${n.data.detection_result.slice(0, 26)}…` : n.data.detection_result}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Node Inspector */}
        <div className="glass-panel-glow rounded-2xl p-5 space-y-4 h-fit">
          <div className="flex items-center gap-2 text-cyan-300 text-xs font-mono uppercase">
            <GitBranch className="w-4 h-4" /> Evidence Inspector
          </div>
          {activeNode ? (
            <div className="space-y-3 text-xs">
              <div>
                <div className="text-slate-400 text-[10px] uppercase font-mono">Node</div>
                <div className="text-base font-bold text-white">{activeNode.label}</div>
              </div>
              <div>
                <span className={`px-2 py-0.5 rounded-full font-mono text-[10px] uppercase ${(POLARITY_STYLES[activeNode.data.polarity] || POLARITY_STYLES.neutral).badge}`}>
                  {activeNode.data.polarity}
                </span>
              </div>
              <div className="space-y-2 border-t border-slate-800 pt-3">
                <div>
                  <span className="text-slate-400 block text-[10px] uppercase">1. Evidence Source</span>
                  <span className="text-slate-200">{activeNode.data.evidence_source}</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px] uppercase">2. Detection Result</span>
                  <span className="text-cyan-200 font-mono">{activeNode.data.detection_result}</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px] uppercase">3. Related Image Region</span>
                  <span className="text-slate-200 font-mono">
                    {activeNode.data.related_region
                      ? `x=${activeNode.data.related_region.x}, y=${activeNode.data.related_region.y}, w=${activeNode.data.related_region.w}, h=${activeNode.data.related_region.h}`
                      : 'Whole image / N/A'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px] uppercase">4. Reliability Limitations</span>
                  <span className="text-amber-200/90 leading-relaxed">{activeNode.data.limitations}</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px] uppercase">5. Model / Module Version</span>
                  <span className="text-slate-300 font-mono">{activeNode.data.model_version}</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-400 flex items-center gap-2"><Info className="w-4 h-4" /> Select any graph node to inspect its details.</div>
          )}
        </div>
      </div>
    </div>
  );
}
