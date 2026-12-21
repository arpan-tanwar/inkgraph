/**
 * MiniHistogram: a tiny dark-LCD bar meter showing a node's transfer curve
 * (from `computeNodeSignalBars`). Pure SVG, recomputed only when the node's
 * type or params change, so node cards stay cheap with zero GPU work.
 */
import type { GraphNode } from "@inkgraph/graph-core";
import { memo, useMemo } from "react";

import { SIGNAL_BAR_COUNT, computeNodeSignalBars } from "../../lib/graph-ops";

export type HistogramInk = "fluoro" | "red" | "blue";

const INK: Readonly<Record<HistogramInk, string>> = {
  fluoro: "#B8FF00",
  red: "#FF3B1D",
  blue: "#1E40FF",
};

export interface MiniHistogramProps {
  readonly node: Pick<GraphNode, "type" | "params">;
  readonly ink?: HistogramInk;
  readonly width?: number;
  readonly height?: number;
  /** Accessible description (defaults to the node type). */
  readonly label?: string;
  /** Override the computed bars (16 values in [0, 1]). */
  readonly bars?: readonly number[];
  readonly className?: string;
}

export const MiniHistogram = memo(function MiniHistogram({
  node,
  ink = "fluoro",
  width = 96,
  height = 28,
  label,
  bars,
  className,
}: MiniHistogramProps) {
  const computed = useMemo(() => bars ?? computeNodeSignalBars(node), [bars, node]);
  const count = computed.length > 0 ? computed.length : SIGNAL_BAR_COUNT;
  const pad = 2;
  const gap = 1;
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;
  const barW = Math.max(1, (innerW - gap * (count - 1)) / count);
  const color = INK[ink];

  return (
    <svg
      className={["hw-histo", className ?? ""].filter(Boolean).join(" ")}
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`${label ?? node.type} transfer curve`}
    >
      <rect x={0} y={0} width={width} height={height} className="hw-histo__screen" />
      {computed.map((v, i) => {
        const x = pad + i * (barW + gap);
        const h = Math.max(1, Math.round(Math.min(1, Math.max(0, v)) * innerH));
        return (
          <g key={i}>
            <rect x={x} y={pad} width={barW} height={innerH} className="hw-histo__ghost" />
            <rect x={x} y={pad + innerH - h} width={barW} height={h} fill={color} />
          </g>
        );
      })}
    </svg>
  );
});
