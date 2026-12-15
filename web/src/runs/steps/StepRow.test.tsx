import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { RunStep } from "../../api/types";
import { loadRun, type RunFixture } from "../../test/fixtures";
import { StepRow } from "./StepRow";
import { stepLabel } from "./labels";

const FIXTURES: RunFixture[] = ["hybrid", "rerank", "agentic", "auto-answer", "auto-agent", "error"];

function renderStep(step: RunStep, onOpenChunk = vi.fn()) {
  render(
    <ul>
      <StepRow step={step} onOpenChunk={onOpenChunk} />
    </ul>,
  );
  return onOpenChunk;
}

const find = (run: RunFixture, name: string) => loadRun(run).steps.find((s) => s.name === name)!;
const expand = () => userEvent.click(screen.getByRole("button", { expanded: false }));

describe("stepLabel", () => {
  it("maps known names and leaves others alone", () => {
    expect(stepLabel("route_signals_step")).toBe("Route signals");
    expect(stepLabel("old_step")).toBe("old_step");
    expect(stepLabel("toString")).toBe("toString");
  });
});

describe("StepRow", () => {
  it("renders every step of every fixture run", async () => {
    for (const name of FIXTURES) {
      for (const step of loadRun(name).steps) {
        const { unmount } = render(
          <ul>
            <StepRow step={step} onOpenChunk={vi.fn()} />
          </ul>,
        );
        expect(screen.getAllByRole("listitem")[0]).toBeInTheDocument();
        await expand();
        expect(screen.getByRole("button", { expanded: true })).toBeInTheDocument();
        unmount();
      }
    }
  });

  it("shows the route, reason and p_agent without expanding", () => {
    const step = find("auto-agent", "route_step");
    const detail = { ...step.detail, route: "agent", reason: "needs two articles", p_agent: 0.8234 };
    renderStep({ ...step, detail });
    expect(screen.getByText("agent")).toBeInTheDocument();
    expect(screen.getByText(/needs two articles/)).toBeInTheDocument();
    expect(screen.getByText(/p=0\.82/)).toBeInTheDocument();
    expect(screen.getByRole("listitem")).toHaveAttribute("data-route", "agent");
  });

  it("does not repeat the summary next to the inline route", () => {
    const step = find("auto-agent", "route_step");
    const detail = { ...step.detail, route: "agent", reason: "needs two articles", p_agent: 0.8 };
    renderStep({ ...step, summary: "SUMMARY-MARKER", detail });
    expect(screen.queryByText("SUMMARY-MARKER")).not.toBeInTheDocument();
    expect(screen.getByText(/needs two articles/)).toBeInTheDocument();
  });

  it("renders a finalize step like a generate step", async () => {
    const step: RunStep = {
      index: 5,
      name: "finalize_step",
      ok: true,
      summary: "finalized",
      usage: null,
      latency_ms: null,
      detail: { answer: "The final answer.", citations: ["c1", "c2"] },
    };
    renderStep(step);
    await expand();
    expect(screen.getByText("The final answer.")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Cited chunks" })).toBeInTheDocument();
    expect(screen.getByText("c1")).toBeInTheDocument();
    expect(document.querySelector("pre")).toBeNull();
  });

  it("marks only route steps with their route", () => {
    renderStep(find("auto-answer", "retrieve_step"));
    expect(screen.getByRole("listitem")).not.toHaveAttribute("data-route");
  });

  it("shows tool arguments and content only once expanded", async () => {
    const step = find("agentic", "tool_step");
    renderStep(step);
    expect(screen.queryByRole("heading", { name: "Arguments" })).not.toBeInTheDocument();
    expect(document.querySelector("pre")).toBeNull();
    await expand();
    expect(screen.getByRole("heading", { name: "Arguments" })).toBeInTheDocument();
    const pres = document.querySelectorAll("pre");
    expect(pres[0].textContent).toBe(step.detail.arguments);
    expect(pres[1].textContent).toBe(step.detail.content);
  });

  it("marks a failed tool step and shows its error", async () => {
    const step = find("agentic", "tool_step");
    renderStep({ ...step, ok: false, detail: { ...step.detail, error: "ToolError: boom" } });
    expect(screen.getByRole("listitem")).toHaveAttribute("data-ok", "false");
    await expand();
    expect(screen.getByRole("alert")).toHaveTextContent("ToolError: boom");
  });

  it("shows the error message of a failed generate step", async () => {
    const step = find("error", "generate_step");
    renderStep(step);
    await expand();
    expect(screen.getByRole("alert")).toHaveTextContent("LLMOutputError: fake failure");
    expect(document.querySelector("pre")).toBeNull();
  });

  it("shows the router tokens and latency of a route step", async () => {
    const step = find("auto-agent", "route_step");
    const detail = {
      ...step.detail,
      usage: { prompt_tokens: 1234, completion_tokens: 56, calls: 1 },
      latency_ms: 1500,
    };
    renderStep({ ...step, detail });
    await expand();
    expect(screen.getByText("1,234 in · 56 out")).toBeInTheDocument();
    expect(screen.getByText("1.5 s")).toBeInTheDocument();
  });

  it("shows the tool name once expanded", async () => {
    const step = find("agentic", "tool_step");
    renderStep(step);
    await expand();
    expect(document.querySelector(".tool-name")).toHaveTextContent(String(step.detail.name));
  });

  it("does not mark a successful step", () => {
    renderStep(find("agentic", "tool_step"));
    expect(screen.getByRole("listitem")).not.toHaveAttribute("data-ok");
  });

  it("renders an unknown step as JSON", async () => {
    const step: RunStep = {
      index: 9,
      name: "old_step",
      ok: true,
      summary: "legacy",
      usage: null,
      latency_ms: null,
      detail: { output: { a: 1 } },
    };
    renderStep(step);
    await expand();
    expect(document.querySelector("pre")!.textContent).toBe(JSON.stringify(step.detail, null, 2));
  });

  it("falls back to JSON when a known step has an unexpected shape", async () => {
    const step = { ...find("hybrid", "retrieve_step"), detail: { chunks: "nope" } };
    renderStep(step);
    await expand();
    expect(document.querySelector("pre")!.textContent).toBe(JSON.stringify(step.detail, null, 2));
  });

  it("renders tool content with HTML as text", async () => {
    const step = find("agentic", "tool_step");
    renderStep({ ...step, detail: { ...step.detail, content: "<script>x</script>" } });
    await expand();
    expect(screen.getByText("<script>x</script>")).toBeInTheDocument();
    expect(document.querySelector("script")).toBeNull();
  });

  it("follows the open prop when controlled", async () => {
    const step = find("hybrid", "retrieve_step");
    const onToggle = vi.fn();
    const { rerender } = render(
      <ul>
        <StepRow step={step} onOpenChunk={vi.fn()} open onToggle={onToggle} />
      </ul>,
    );
    const toggle = screen.getByRole("button", { name: "Collapse Retrieve step 2" });
    await userEvent.click(toggle);
    expect(onToggle).toHaveBeenCalledTimes(1);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    rerender(
      <ul>
        <StepRow step={step} onOpenChunk={vi.fn()} open={false} onToggle={onToggle} />
      </ul>,
    );
    expect(screen.getByRole("button", { name: "Expand Retrieve step 2" })).toBeInTheDocument();
  });

  it("opens a chunk from a retrieve step", async () => {
    const step = find("hybrid", "retrieve_step");
    const first = (step.detail.chunks as { chunk_id: string; heading: string }[])[0];
    const onOpenChunk = renderStep(step);
    await expand();
    await userEvent.click(screen.getByText(first.heading));
    expect(onOpenChunk).toHaveBeenCalledWith(first.chunk_id, first.heading);
  });
});

describe("long-context steps", () => {
  const base = find("hybrid", "generate_step");

  it("labels the context and answer steps", () => {
    expect(stepLabel("context_step")).toBe("Context");
    expect(stepLabel("long_answer_step")).toBe("Generate");
  });

  it("shows how many chunks and tokens went into the context", async () => {
    renderStep({
      ...base,
      name: "context_step",
      summary: "context: 789 chunks, ~210000 tokens",
      usage: null,
      detail: { chunks: 789, estimated_tokens: 210000 },
    });
    await expand();
    expect(screen.getByText("789 chunks, about 210,000 tokens")).toBeInTheDocument();
  });

  it("shows the answer of the long-context call like a generate step", async () => {
    renderStep({ ...base, name: "long_answer_step", detail: { answer: "Sì.", citations: ["c1"] } });
    await expand();
    expect(screen.getByText("Sì.")).toBeInTheDocument();
    expect(screen.getByText("c1")).toBeInTheDocument();
  });
});
