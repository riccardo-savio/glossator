import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { loadRun, type RunFixture } from "../../test/fixtures";
import { StepGraph } from "./StepGraph";

const FIXTURES: RunFixture[] = ["hybrid", "rerank", "agentic", "auto-answer", "auto-agent", "error"];

describe("StepGraph", () => {
  it("renders one button per step for every fixture", () => {
    for (const name of FIXTURES) {
      const { steps } = loadRun(name);
      const { unmount } = render(<StepGraph steps={steps} running={false} onSelect={vi.fn()} />);
      expect(screen.getAllByRole("button")).toHaveLength(steps.length);
      unmount();
    }
  });

  it("calls onSelect with the step index", async () => {
    const onSelect = vi.fn();
    render(<StepGraph steps={loadRun("agentic").steps} running={false} onSelect={onSelect} />);
    await userEvent.click(screen.getByRole("button", { name: "search step 4" }));
    expect(onSelect).toHaveBeenCalledWith(4);
  });

  it("marks failed steps", () => {
    render(<StepGraph steps={loadRun("error").steps} running={false} onSelect={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Generate step 3" })).toHaveAttribute("data-ok", "false");
    expect(screen.getByRole("button", { name: "Retrieve step 2" })).not.toHaveAttribute("data-ok");
  });

  it("shows a pending node while running", () => {
    const { steps } = loadRun("hybrid");
    const { rerender } = render(<StepGraph steps={steps} running onSelect={vi.fn()} />);
    expect(screen.getByLabelText("Running")).toBeInTheDocument();
    rerender(<StepGraph steps={steps} running={false} onSelect={vi.fn()} />);
    expect(screen.queryByLabelText("Running")).not.toBeInTheDocument();
  });

  it("captions the hovered step with its summary and tokens", async () => {
    const step = { ...loadRun("hybrid").steps[2], summary: "answer with 2 citations" };
    step.usage = { prompt_tokens: 1200, completion_tokens: 34, calls: 1 };
    const { container } = render(<StepGraph steps={[step]} running={false} onSelect={vi.fn()} />);
    const caption = container.querySelector("figcaption")!;
    expect(caption).not.toHaveTextContent("answer with 2 citations");
    await userEvent.hover(screen.getByRole("button", { name: "Generate step 3" }));
    expect(caption).toHaveTextContent("answer with 2 citations");
    expect(caption).toHaveTextContent("1,234 tok");
    await userEvent.unhover(screen.getByRole("button", { name: "Generate step 3" }));
    expect(caption).not.toHaveTextContent("answer with 2 citations");
  });

  it("labels the branch the router did not take", () => {
    const { container } = render(
      <StepGraph steps={loadRun("auto-agent").steps} running={false} onSelect={vi.fn()} />,
    );
    expect(container.querySelector(".step-graph-ghost")).toHaveTextContent("answer");
  });
});
