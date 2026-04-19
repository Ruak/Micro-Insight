import type { Segment } from "../types";

interface SignalChartProps {
  segment: Segment | null;
  tab: "mol" | "au" | "alignment";
}

function buildBars(segment: Segment | null, tab: "mol" | "au" | "alignment") {
  if (!segment) {
    return { label: "等待结果", items: [] as Array<{ label: string; value: number }> };
  }

  if (tab === "mol") {
    return {
      label: "MOL 主标签与置信走势",
      items: [
        { label: "Top1 均值", value: segment.mol_signals.top1_prob_mean },
        { label: "Top1 峰值", value: segment.mol_signals.top1_prob_peak },
        { label: "有效比", value: segment.mol_signals.valid_ratio },
        { label: "低熵度", value: 1 - segment.mol_signals.entropy_mean },
      ],
    };
  }

  if (tab === "au") {
    return {
      label: "当前时间窗内最活跃 AU",
      items: segment.au_signals.active_aus.slice(0, 6).map((item) => ({
        label: item.au,
        value: Math.min(1, item.int_peak / 3),
      })),
    };
  }

  return {
    label: "语言与表情的对齐评分",
    items: [
      { label: "证据强度", value: segment.fusion_scores.evidence_strength },
      { label: "跨模态一致", value: (segment.fusion_scores.cross_modal_agreement + 1) / 2 },
      { label: "低不确定", value: 1 - segment.fusion_scores.uncertainty },
    ],
  };
}

export function SignalChart({ segment, tab }: SignalChartProps) {
  const chart = buildBars(segment, tab);
  const width = 620;
  const height = 240;
  const padding = 36;
  const gap = 18;
  const barCount = Math.max(chart.items.length, 1);
  const barWidth = (width - padding * 2 - gap * (barCount - 1)) / barCount;

  return (
    <div className="signal-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={chart.label}>
        {chart.items.map((item, index) => {
          const x = padding + index * (barWidth + gap);
          const barHeight = item.value * 138;
          const y = height - padding - barHeight;
          return (
            <g key={item.label}>
              <rect className="signal-chart__ghost" x={x} y={height - padding - 138} width={barWidth} height={138} rx={18} />
              <rect className="signal-chart__bar" x={x} y={y} width={barWidth} height={barHeight} rx={18} />
              <text x={x + barWidth / 2} y={height - 14} textAnchor="middle" className="signal-chart__label">
                {item.label}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="signal-chart__caption">{chart.label}</p>
    </div>
  );
}
