import React, { useState } from 'react';
import { GitBranch, Info } from 'lucide-react';
import { EmptyInvestigationState, SectionHeader } from '../components/ShellComponents';
import type { GraphNode, Investigation, PageId } from '../types/forensics';

const POLARITY_STYLES: Record<string, { stroke: string; badge: string; border: string }> = {
  supporting: { stroke: '#73A584', badge: 'bg-[#5E8F6E]/15 text-[#9CC7A8] border-[#6F9E7E]/40', border: '#6F9E7E' },
  contradictory: { stroke: '#C96060', badge: 'bg-[#B84A4A]/15 text-[#E09393] border-[#B84F4F]/40', border: '#B84F4F' },
  warning: { stroke: '#C99646', badge: 'bg-[#C48F3F]/15 text-[#E0BC7A] border-[#C48F3F]/40', border: '#C48F3F' },
  neutral: { stroke: '#8E877D', badge: 'bg-[#2A2723]/60 text-[#A39B90] border-[#3C3731]', border: '#4C463E' },
};

export function EvidenceGraphPage({
  investigation,
  onNavigate,
}: {
  investigation: Investigation | null;
  onNavigate: (p: PageId) => void;
}) {
  const [selected, setSelected] = useState<GraphNode | null>(null);

  if (!investigation) {
    return <EmptyInvestigationState moduleName="Evidence DNA Graph" onNavigate={onNavigate} />;
  }

  const nodes = investigation.graph?.nodes || [];
  const edges = investigation.graph?.edges || [];
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const activeNode = selected || nodes.find((n) => n.type === 'verdict') || nodes[0] || null;

  const NODE_W = 190;
  const NODE_H = 62;
  const maxY = Math.max(720, ...nodes.map((n) => n.y + 110));

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="Traceable Reasoning · Directed Evidence Graph"
        title="Evidence DNA Graph"
        subtitle="Dynamically generated from stored backend outputs with zero hardcoded relationships. Select any node to examine its source, polarity, model version, and known limitations."
      />

      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[10.5px] font-mono uppercase tracking-[0.12em]">
        <span className="inline-flex items-center gap-1.5 text-[#9CC7A8]">
          <span className="w-2 h-2 bg-[#73A584]" /> Supporting
        </span>
        <span className="inline-flex items-center gap-1.5 text-[#E09393]">
          <span className="w-2 h-2 bg-[#C96060]" /> Contradictory
        </span>
        <span className="inline-flex items-center gap-1.5 text-[#E0BC7A]">
          <span className="w-2 h-2 bg-[#C99646]" /> Warning
        </span>
        <span className="inline-flex items-center gap-1.5 text-[#A39B90]">
          <span className="w-2 h-2 bg-[#8E877D]" /> Neutral
        </span>
        <span className="text-[#70695F] ml-auto">
          {nodes.length} nodes · {edges.length} edges
        </span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-px bg-[#2A2723] border border-[#2A2723]">
        {/* Architectural Drafting Plane */}
        <div className="xl:col-span-9 drafting-grid p-4 overflow-auto">
          <svg width={1140} height={maxY} viewBox={`0 0 1140 ${maxY}`} className="min-w-[920px]">
            <defs>
              <marker id="arr-supporting" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <path d="M0,0 L7,3.5 L0,7 Z" fill="#73A584" />
              </marker>
              <marker id="arr-contradictory" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <path d="M0,0 L7,3.5 L0,7 Z" fill="#C96060" />
              </marker>
              <marker id="arr-warning" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <path d="M0,0 L7,3.5 L0,7 Z" fill="#C99646" />
              </marker>
              <marker id="arr-neutral" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <path d="M0,0 L7,3.5 L0,7 Z" fill="#70695F" />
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
              const mKey = ['supporting', 'contradictory', 'warning', 'neutral'].includes(e.polarity)
                ? e.polarity
                : 'neutral';
              return (
                <path
                  key={e.id}
                  d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                  fill="none"
                  stroke={st.stroke}
                  strokeOpacity={0.62}
                  strokeWidth={1.3}
                  markerEnd={`url(#arr-${mKey})`}
                />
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
                    rx={2}
                    fill={isSel ? '#211C18' : '#171512'}
                    stroke={isSel ? '#C96A3A' : st.border}
                    strokeWidth={isSel ? 2 : 1}
                  />
                  {/* Left polarity accent bar */}
                  <rect x={0} y={0} width={3} height={NODE_H} fill={isSel ? '#C96A3A' : st.stroke} />
                  <text x={12} y={19} fill="#8E877D" fontSize={8.5} fontFamily="JetBrains Mono, monospace">
                    {n.type.toUpperCase()}
                  </text>
                  <text x={12} y={36} fill="#F2EFE9" fontSize={11.5} fontWeight={600} fontFamily="Inter, sans-serif">
                    {n.label.length > 22 ? `${n.label.slice(0, 21)}…` : n.label}
                  </text>
                  <text x={12} y={51} fill={st.stroke} fontSize={9} fontFamily="JetBrains Mono, monospace">
                    {n.data.detection_result.length > 26
                      ? `${n.data.detection_result.slice(0, 25)}…`
                      : n.data.detection_result}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Hairline Evidence Inspector */}
        <aside className="xl:col-span-3 bg-[#171512] p-5 space-y-5">
          <div className="flex items-center gap-2 text-[#C96A3A] text-[10px] font-mono uppercase tracking-[0.2em] border-b border-[#2A2723] pb-3">
            <GitBranch className="w-3.5 h-3.5" /> Evidence Inspector
          </div>
          {activeNode ? (
            <div className="space-y-4 text-xs">
              <div className="space-y-2">
                <div className="text-[9.5px] font-mono uppercase tracking-[0.14em] text-[#70695F]">Selected Node</div>
                <div className="text-base font-semibold text-[#F2EFE9] leading-snug">{activeNode.label}</div>
                <span
                  className={`inline-block px-2 py-0.5 font-mono text-[9.5px] uppercase tracking-[0.1em] border ${
                    (POLARITY_STYLES[activeNode.data.polarity] || POLARITY_STYLES.neutral).badge
                  }`}
                >
                  {activeNode.data.polarity}
                </span>
              </div>

              <dl className="divide-y divide-[#23201C] border-t border-[#2A2723]">
                <div className="py-3 space-y-0.5">
                  <dt className="text-[#70695F] text-[9.5px] font-mono uppercase tracking-[0.12em]">
                    01 · Evidence Source
                  </dt>
                  <dd className="text-[#F2EFE9]">{activeNode.data.evidence_source}</dd>
                </div>
                <div className="py-3 space-y-0.5">
                  <dt className="text-[#70695F] text-[9.5px] font-mono uppercase tracking-[0.12em]">
                    02 · Detection Result
                  </dt>
                  <dd className="text-[#E8A582] font-mono break-words">{activeNode.data.detection_result}</dd>
                </div>
                <div className="py-3 space-y-0.5">
                  <dt className="text-[#70695F] text-[9.5px] font-mono uppercase tracking-[0.12em]">
                    03 · Related Region
                  </dt>
                  <dd className="text-[#D7D1C8] font-mono text-[11px]">
                    {activeNode.data.related_region
                      ? `x=${activeNode.data.related_region.x}, y=${activeNode.data.related_region.y}, w=${activeNode.data.related_region.w}, h=${activeNode.data.related_region.h}`
                      : 'Whole image / N/A'}
                  </dd>
                </div>
                <div className="py-3 space-y-0.5">
                  <dt className="text-[#70695F] text-[9.5px] font-mono uppercase tracking-[0.12em]">
                    04 · Reliability Limitations
                  </dt>
                  <dd className="text-[#E0BC7A]/90 leading-relaxed">{activeNode.data.limitations}</dd>
                </div>
                <div className="py-3 space-y-0.5">
                  <dt className="text-[#70695F] text-[9.5px] font-mono uppercase tracking-[0.12em]">
                    05 · Module Version
                  </dt>
                  <dd className="text-[#A39B90] font-mono text-[10.5px] break-all">
                    {activeNode.data.model_version}
                  </dd>
                </div>
              </dl>
            </div>
          ) : (
            <div className="text-xs text-[#8E877D] flex items-center gap-2">
              <Info className="w-4 h-4 shrink-0" /> Click any node on the drafting plane to inspect its record.
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
