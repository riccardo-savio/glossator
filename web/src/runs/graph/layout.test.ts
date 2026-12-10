import { describe, expect, it } from "vitest";
import type { RunStep } from "../../api/types";
import { loadRun } from "../../test/fixtures";
import { layoutSteps } from "./layout";

const step = (index: number, name: string, detail: Record<string, unknown> = {}): RunStep => ({
  index,
  name,
  ok: true,
  summary: "",
  usage: null,
  latency_ms: null,
  detail,
});

describe("layoutSteps", () => {
  it("lays a hybrid run on one line", () => {
    const g = layoutSteps(loadRun("hybrid").steps, false);
    expect(g.nodes.map((n) => n.label)).toEqual(["Corpus", "Retrieve", "Generate"]);
    expect(g.nodes.map((n) => n.col)).toEqual([0, 1, 2]);
    expect(g.nodes.every((n) => n.row === 0 && n.lane === "pipeline")).toBe(true);
    expect(g.edges).toEqual([
      { from: "s1", to: "s2" },
      { from: "s2", to: "s3" },
    ]);
    expect(g.ghost).toBeNull();
    expect(g.cols).toBe(3);
    expect(g.rows).toBe(1);
  });

  it("hangs tools under the model turn and ends on answer", () => {
    const g = layoutSteps(loadRun("agentic").steps, false);
    const model = g.nodes.find((n) => n.stepIndex === 3)!;
    const tool = g.nodes.find((n) => n.stepIndex === 4)!;
    expect(model.kind).toBe("model");
    expect(tool).toMatchObject({ kind: "tool", label: "search", col: model.col, row: 1 });
    expect(g.edges).toContainEqual({ from: "s3", to: "s4" });
    expect(g.edges).toContainEqual({ from: "s3", to: "s5" });
    const last = g.nodes[g.nodes.length - 1];
    expect(last).toMatchObject({ kind: "end", label: "answer", row: 0 });
    expect(g.nodes.map((n) => n.lane)).toEqual(["pipeline", "agent", "agent", "agent", "agent"]);
  });

  it("stacks several tool calls of one turn", () => {
    const steps = loadRun("agentic").steps;
    const tool = steps.find((s) => s.name === "tool_step")!;
    const twoTools = [
      ...steps.filter((s) => s.index <= tool.index),
      { ...tool, index: tool.index + 1 },
      ...steps.filter((s) => s.index > tool.index).map((s) => ({ ...s, index: s.index + 1 })),
    ];
    const g = layoutSteps(twoTools, false);
    const tools = g.nodes.filter((n) => n.kind === "tool");
    expect(tools.map((n) => n.row)).toEqual([1, 2]);
    expect(new Set(tools.map((n) => n.col)).size).toBe(1);
    expect(g.rows).toBe(3);
  });

  it("forks at the route with a ghost branch", () => {
    const agent = layoutSteps(loadRun("auto-agent").steps, false);
    const route = agent.nodes.find((n) => n.kind === "route")!;
    expect(route).toMatchObject({ label: "agent", lane: "pipeline" });
    expect(agent.ghost).toEqual({ route: "answer", col: route.col });
    const after = agent.nodes.filter((n) => n.stepIndex !== null && n.stepIndex > route.stepIndex!);
    expect(after.length).toBeGreaterThan(0);
    expect(after.every((n) => n.lane === "agent")).toBe(true);

    const answer = layoutSteps(loadRun("auto-answer").steps, false);
    expect(answer.ghost?.route).toBe("agent");
    expect(answer.nodes.find((n) => n.label === "Generate")?.lane).toBe("answer");
  });

  it("adds a pending node while running", () => {
    const g = layoutSteps(loadRun("hybrid").steps, true);
    const last = g.nodes[g.nodes.length - 1];
    expect(last).toMatchObject({ key: "pending", kind: "pending", col: 3, row: 0, stepIndex: null });
    expect(g.edges).toContainEqual({ from: "s3", to: "pending" });

    const empty = layoutSteps([], true);
    expect(empty.nodes).toHaveLength(1);
    expect(empty.cols).toBe(1);
    expect(empty.edges).toEqual([]);
  });

  it("keeps a turn whose answer was rejected as a model turn", () => {
    const turn = (index: number, ...names: string[]) =>
      step(index, "agent_turn_step", { tool_calls: names.map((name) => ({ name, arguments: "{}" })) });
    const g = layoutSteps(
      [
        step(1, "corpus_step"),
        step(2, "capabilities_step"),
        turn(3, "search"),
        step(4, "tool_step", { name: "search" }),
        turn(5, "search", "answer"),
        step(6, "tool_step", { name: "search" }),
        turn(7, "answer"),
      ],
      false,
    );
    const byIndex = (i: number) => g.nodes.find((n) => n.stepIndex === i)!;
    expect(byIndex(5)).toMatchObject({ kind: "model", label: "Model" });
    expect(byIndex(6)).toMatchObject({ col: byIndex(5).col, row: 1 });
    expect(g.edges).toContainEqual({ from: "s5", to: "s6" });
    expect(byIndex(7)).toMatchObject({ kind: "end", label: "answer" });
    expect(g.nodes.filter((n) => n.kind === "end")).toHaveLength(1);
  });

  it("does not end on an answer call while the run is still going", () => {
    const g = layoutSteps(
      [step(1, "agent_turn_step", { tool_calls: [{ name: "answer", arguments: "{}" }] })],
      true,
    );
    expect(g.nodes[0].kind).toBe("model");
  });

  it("gives an orphan tool step its own column", () => {
    const g = layoutSteps([step(1, "tool_step", { name: "search" })], false);
    expect(g.nodes[0]).toMatchObject({ kind: "tool", col: 0, row: 0 });
  });

  it("labels unknown steps with stepLabel", () => {
    const g = layoutSteps([step(1, "old_step")], false);
    expect(g.nodes[0]).toMatchObject({ kind: "box", label: "old_step", lane: "pipeline" });
  });

  it("carries latency, tokens and ok from the step", () => {
    const failed = loadRun("error").steps.find((s) => !s.ok)!;
    const g = layoutSteps(loadRun("error").steps, false);
    const node = g.nodes.find((n) => n.stepIndex === failed.index)!;
    expect(node.ok).toBe(false);
    expect(node.latencyMs).toBe(failed.latency_ms);
    const withUsage = { ...step(1, "generate_step"), usage: { prompt_tokens: 10, completion_tokens: 5, calls: 1 } };
    expect(layoutSteps([withUsage], false).nodes[0].tokens).toBe(15);
  });
});
