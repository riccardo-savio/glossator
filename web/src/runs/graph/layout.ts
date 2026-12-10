// Turns a run's steps into a small left-to-right graph on a grid: one column per step on the
// main line (row 0), with the tools a model turn calls stacked under it (rows 1..n).
import type { Route, RunStep } from "../../api/types";
import { stepLabel } from "../steps/labels";

export type NodeKind = "box" | "route" | "model" | "tool" | "end" | "pending";
export type Lane = "pipeline" | "agent" | "answer";

export interface GraphNode {
  key: string;
  stepIndex: number | null;
  kind: NodeKind;
  label: string;
  lane: Lane;
  ok: boolean;
  col: number;
  row: number;
  latencyMs: number | null;
  tokens: number | null;
  summary: string;
}

export interface GraphEdge {
  from: string;
  to: string;
}

// The route not taken, drawn as a dashed stub at row 1 of `col` (the route's own column).
export interface GhostBranch {
  route: Route;
  col: number;
}

export interface StepGraph {
  nodes: GraphNode[];
  edges: GraphEdge[];
  ghost: GhostBranch | null;
  cols: number;
  rows: number;
}

// Without a router, these steps are the agent's (the `agentic` strategy).
const AGENT_STEPS = new Set(["capabilities_step", "agent_turn_step", "tool_step", "finalize_step"]);

const asRoute = (v: unknown): Route | null => (v === "agent" || v === "answer" ? v : null);

function callsAnswer(step: RunStep): boolean {
  const calls = step.detail.tool_calls;
  return (
    Array.isArray(calls) &&
    calls.some((c) => typeof c === "object" && c !== null && (c as { name?: unknown }).name === "answer")
  );
}

function kindAndLabel(step: RunStep): { kind: NodeKind; label: string } {
  switch (step.name) {
    case "route_step":
      return { kind: "route", label: typeof step.detail.route === "string" ? step.detail.route : "Route" };
    // Becomes the "answer" end node only as the last step of a finished run: an answer call
    // with bad arguments is rejected and the agent goes on.
    case "agent_turn_step":
      return { kind: "model", label: "Model" };
    case "tool_step":
      return { kind: "tool", label: typeof step.detail.name === "string" ? step.detail.name : "Tool" };
    default:
      return { kind: "box", label: stepLabel(step.name) };
  }
}

export function layoutSteps(steps: RunStep[], running: boolean): StepGraph {
  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];
  let ghost: GhostBranch | null = null;
  let route: Route | null = null;
  let col = -1;
  let lastMain: GraphNode | null = null;
  let lastModel: GraphNode | null = null;
  const toolsUnder = new Map<string, number>();

  for (const step of [...steps].sort((a, b) => a.index - b.index)) {
    const { kind, label } = kindAndLabel(step);
    const lane: Lane =
      step.name === "route_step" ? "pipeline" : (route ?? (AGENT_STEPS.has(step.name) ? "agent" : "pipeline"));
    const node: GraphNode = {
      key: `s${step.index}`,
      stepIndex: step.index,
      kind,
      label,
      lane,
      ok: step.ok,
      col: 0,
      row: 0,
      latencyMs: step.latency_ms,
      tokens: step.usage ? step.usage.prompt_tokens + step.usage.completion_tokens : null,
      summary: step.summary,
    };

    if (step.name === "tool_step" && lastModel !== null) {
      const row = (toolsUnder.get(lastModel.key) ?? 0) + 1;
      toolsUnder.set(lastModel.key, row);
      node.col = lastModel.col;
      node.row = row;
      edges.push({ from: lastModel.key, to: node.key });
    } else {
      node.col = ++col;
      if (lastMain !== null) edges.push({ from: lastMain.key, to: node.key });
      lastMain = node;
      if (kind === "model") lastModel = node;
    }
    nodes.push(node);

    if (step.name === "route_step") {
      route = asRoute(step.detail.route);
      if (route !== null) ghost = { route: route === "agent" ? "answer" : "agent", col: node.col };
    }
  }

  const lastStep = steps.reduce<RunStep | null>((a, b) => (a === null || b.index > a.index ? b : a), null);
  if (!running && lastStep?.name === "agent_turn_step" && callsAnswer(lastStep)) {
    const end = nodes.find((n) => n.stepIndex === lastStep.index)!;
    end.kind = "end";
    end.label = "answer";
  }

  if (running) {
    const pending: GraphNode = {
      key: "pending",
      stepIndex: null,
      kind: "pending",
      label: "",
      lane: nodes.length > 0 ? nodes[nodes.length - 1].lane : "pipeline",
      ok: true,
      col: ++col,
      row: 0,
      latencyMs: null,
      tokens: null,
      summary: "",
    };
    if (lastMain !== null) edges.push({ from: lastMain.key, to: pending.key });
    nodes.push(pending);
  }

  const rows = nodes.reduce((m, n) => Math.max(m, n.row + 1), ghost ? 2 : 1);
  return { nodes, edges, ghost, cols: col + 1, rows };
}
