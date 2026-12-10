import { useEffect, useRef, useState } from "react";
import type { RunStep } from "../../api/types";
import { formatMs, formatTokens } from "../metrics";
import { layoutSteps, type GraphNode, type Lane } from "./layout";

// Grid geometry, in px. Edges and lane bands are SVG; nodes are HTML buttons placed on top.
const CELL_W = 132;
const CELL_H = 52;
const PAD = 10;
const NODE_W = 112;
const NODE_H = 38;
const TOOL_W = 116;
const TOOL_H = 30;

const cx = (col: number) => PAD + col * CELL_W + CELL_W / 2;
const cy = (row: number) => PAD + row * CELL_H + CELL_H / 2;
const size = (n: GraphNode) => (n.kind === "tool" ? [TOOL_W, TOOL_H] : [NODE_W, NODE_H]);

interface Band {
  lane: Exclude<Lane, "pipeline">;
  from: number;
  to: number;
}

// Contiguous columns of the main line whose step is in the agent or answer lane.
function bands(nodes: GraphNode[]): Band[] {
  const out: Band[] = [];
  for (const n of nodes) {
    if (n.row !== 0 || n.lane === "pipeline") continue;
    const last = out[out.length - 1];
    if (last && last.lane === n.lane && last.to === n.col - 1) last.to = n.col;
    else out.push({ lane: n.lane, from: n.col, to: n.col });
  }
  return out;
}

function caption(n: GraphNode | undefined): string {
  if (n === undefined) return "Click a step to open it in the list.";
  const parts = [n.kind === "tool" ? `${n.label} (tool)` : n.label];
  if (n.latencyMs !== null) parts.push(formatMs(n.latencyMs));
  if (n.tokens !== null) parts.push(`${formatTokens(n.tokens)} tok`);
  return n.summary ? `${parts.join(" · ")} — ${n.summary}` : parts.join(" · ");
}

interface Props {
  steps: RunStep[];
  running: boolean;
  onSelect: (stepIndex: number) => void;
}

export function StepGraph({ steps, running, onSelect }: Props) {
  const [hovered, setHovered] = useState<string | null>(null);
  const graph = layoutSteps(steps, running);
  const byKey = new Map(graph.nodes.map((n) => [n.key, n]));
  const width = graph.cols * CELL_W + 2 * PAD;
  const height = graph.rows * CELL_H + 2 * PAD;
  const route = graph.nodes.find((n) => n.kind === "route");

  // While the run grows, keep the newest node in view, unless the user scrolled away from the
  // end to look at earlier steps.
  const scroller = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const nodeCount = graph.nodes.length;
  useEffect(() => {
    const el = scroller.current;
    if (running && follow.current && el) el.scrollLeft = el.scrollWidth;
  }, [nodeCount, running]);
  const onScroll = () => {
    const el = scroller.current;
    if (el) follow.current = el.scrollLeft + el.clientWidth >= el.scrollWidth - 8;
  };

  return (
    <figure className="step-graph" aria-label="Run steps graph">
      <div className="step-graph-scroll" ref={scroller} onScroll={onScroll}>
        <div className="step-graph-canvas" style={{ width, height }}>
          <svg width={width} height={height} aria-hidden="true">
            {bands(graph.nodes).map((b) => (
              <rect
                key={`${b.lane}-${b.from}`}
                className="step-graph-band"
                data-lane={b.lane}
                x={PAD + b.from * CELL_W + 2}
                y={2}
                width={(b.to - b.from + 1) * CELL_W - 4}
                height={height - 4}
                rx={6}
              />
            ))}
            {graph.edges.map((e) => {
              const a = byKey.get(e.from)!;
              const b = byKey.get(e.to)!;
              const d =
                a.row === b.row
                  ? `M${cx(a.col) + size(a)[0] / 2} ${cy(a.row)} H${cx(b.col) - size(b)[0] / 2}`
                  : `M${cx(a.col)} ${cy(a.row) + size(a)[1] / 2} V${cy(b.row) - size(b)[1] / 2}`;
              return <path key={`${e.from}-${e.to}`} className="step-graph-edge" d={d} />;
            })}
            {graph.ghost && route && (
              <path
                className="step-graph-ghost-edge"
                data-route={graph.ghost.route}
                d={`M${cx(route.col)} ${cy(0) + NODE_H / 2} V${cy(1) - 9}`}
              />
            )}
          </svg>
          {graph.ghost && (
            <span
              className="step-graph-ghost"
              data-route={graph.ghost.route}
              style={{ left: cx(graph.ghost.col), top: cy(1) }}
            >
              {graph.ghost.route}
            </span>
          )}
          {graph.nodes.map((n) => {
            const [w, h] = size(n);
            const style = { left: cx(n.col) - w / 2, top: cy(n.row) - h / 2, width: w, height: h };
            if (n.stepIndex === null) {
              return (
                <span
                  key={n.key}
                  className="step-graph-node"
                  data-kind="pending"
                  data-lane={n.lane}
                  aria-label="Running"
                  style={style}
                />
              );
            }
            const index = n.stepIndex;
            return (
              <button
                key={n.key}
                type="button"
                className="step-graph-node"
                data-kind={n.kind}
                data-lane={n.lane}
                data-route={n.kind === "route" ? n.label : undefined}
                data-ok={n.ok ? undefined : "false"}
                aria-label={`${n.label} step ${index}`}
                style={style}
                onClick={() => onSelect(index)}
                onMouseEnter={() => setHovered(n.key)}
                onMouseLeave={() => setHovered(null)}
                onFocus={() => setHovered(n.key)}
                onBlur={() => setHovered(null)}
              >
                <span className="step-graph-label">{n.label}</span>
                {n.latencyMs !== null && <span className="step-graph-ms">{formatMs(n.latencyMs)}</span>}
              </button>
            );
          })}
        </div>
      </div>
      <figcaption>{caption(hovered === null ? undefined : byKey.get(hovered))}</figcaption>
    </figure>
  );
}
