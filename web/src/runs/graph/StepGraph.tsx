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

export type Orientation = "horizontal" | "vertical";

interface Point {
  x: number;
  y: number;
}

// The layout's grid is (col = main line, row = tools below a turn). Horizontal draws the main
// line left to right; vertical swaps the axes, so it runs top to bottom and tools fan out to
// the right. Cell sizes stay with the screen axes: 132 px across, 52 px down.
function at(o: Orientation, col: number, row: number): Point {
  const [across, down] = o === "horizontal" ? [col, row] : [row, col];
  return { x: PAD + across * CELL_W + CELL_W / 2, y: PAD + down * CELL_H + CELL_H / 2 };
}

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
  orientation?: Orientation;
}

export function StepGraph({ steps, running, onSelect, orientation = "horizontal" }: Props) {
  const [hovered, setHovered] = useState<string | null>(null);
  const graph = layoutSteps(steps, running);
  const byKey = new Map(graph.nodes.map((n) => [n.key, n]));
  const horizontal = orientation === "horizontal";
  const [across, down] = horizontal ? [graph.cols, graph.rows] : [graph.rows, graph.cols];
  const width = across * CELL_W + 2 * PAD;
  const height = down * CELL_H + 2 * PAD;
  const route = graph.nodes.find((n) => n.kind === "route");
  const pos = (n: GraphNode) => at(orientation, n.col, n.row);

  // While the run grows, keep the newest node in view, unless the user scrolled away from the
  // end to look at earlier steps.
  const scroller = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const nodeCount = graph.nodes.length;
  useEffect(() => {
    const el = scroller.current;
    if (!running || !follow.current || !el) return;
    if (horizontal) el.scrollLeft = el.scrollWidth;
    else el.scrollTop = el.scrollHeight;
  }, [nodeCount, running, horizontal]);
  const onScroll = () => {
    const el = scroller.current;
    if (!el) return;
    follow.current = horizontal
      ? el.scrollLeft + el.clientWidth >= el.scrollWidth - 8
      : el.scrollTop + el.clientHeight >= el.scrollHeight - 8;
  };

  return (
    <figure className="step-graph" data-orientation={orientation} aria-label="Run steps graph">
      <div className="step-graph-scroll" ref={scroller} onScroll={onScroll}>
        <div className="step-graph-canvas" style={{ width, height }}>
          <svg width={width} height={height} aria-hidden="true">
            {bands(graph.nodes).map((b) => {
              // A band spans its columns along the main line and the whole graph across it.
              const start = PAD + b.from * (horizontal ? CELL_W : CELL_H) + 2;
              const length = (b.to - b.from + 1) * (horizontal ? CELL_W : CELL_H) - 4;
              return (
                <rect
                  key={`${b.lane}-${b.from}`}
                  className="step-graph-band"
                  data-lane={b.lane}
                  x={horizontal ? start : 2}
                  y={horizontal ? 2 : start}
                  width={horizontal ? length : width - 4}
                  height={horizontal ? height - 4 : length}
                  rx={6}
                />
              );
            })}
            {graph.edges.map((e) => {
              const a = byKey.get(e.from)!;
              const b = byKey.get(e.to)!;
              const [pa, pb] = [pos(a), pos(b)];
              // Main-line links run along the main axis, tool links across it.
              const sideways = (a.row === b.row) === horizontal;
              const d = sideways
                ? `M${pa.x + size(a)[0] / 2} ${pa.y} H${pb.x - size(b)[0] / 2}`
                : `M${pa.x} ${pa.y + size(a)[1] / 2} V${pb.y - size(b)[1] / 2}`;
              return <path key={`${e.from}-${e.to}`} className="step-graph-edge" d={d} />;
            })}
            {graph.ghost && route && (
              <path
                className="step-graph-ghost-edge"
                data-route={graph.ghost.route}
                d={
                  horizontal
                    ? `M${pos(route).x} ${pos(route).y + NODE_H / 2} V${at(orientation, graph.ghost.col, 1).y - 9}`
                    : `M${pos(route).x + NODE_W / 2} ${pos(route).y} H${at(orientation, graph.ghost.col, 1).x - 30}`
                }
              />
            )}
          </svg>
          {graph.ghost && (
            <span
              className="step-graph-ghost"
              data-route={graph.ghost.route}
              style={(() => {
                const q = at(orientation, graph.ghost.col, 1);
                return { left: horizontal ? q.x : q.x - 30, top: q.y };
              })()}
            >
              {graph.ghost.route}
            </span>
          )}
          {graph.nodes.map((n) => {
            const [w, h] = size(n);
            const p = pos(n);
            const style = { left: p.x - w / 2, top: p.y - h / 2, width: w, height: h };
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
