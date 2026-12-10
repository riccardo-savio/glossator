import { fireEvent, render, screen } from "@testing-library/react";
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

  it("follows new steps unless the user scrolled away", () => {
    const { steps } = loadRun("agentic");
    const { container, rerender } = render(
      <StepGraph steps={steps.slice(0, 2)} running onSelect={vi.fn()} />,
    );
    const scroller = container.querySelector<HTMLElement>(".step-graph-scroll")!;
    let left = 0;
    let width = 600;
    Object.defineProperty(scroller, "clientWidth", { configurable: true, get: () => 300 });
    Object.defineProperty(scroller, "scrollWidth", { configurable: true, get: () => width });
    Object.defineProperty(scroller, "scrollLeft", {
      configurable: true,
      get: () => left,
      set: (v: number) => {
        left = v;
      },
    });

    rerender(<StepGraph steps={steps.slice(0, 3)} running onSelect={vi.fn()} />);
    expect(left).toBe(600);

    left = 0; // the user scrolls back to the start
    fireEvent.scroll(scroller);
    width = 700;
    rerender(<StepGraph steps={steps.slice(0, 4)} running onSelect={vi.fn()} />);
    expect(left).toBe(0);
  });

  it("runs top to bottom when vertical", () => {
    render(
      <StepGraph steps={loadRun("agentic").steps} running={false} onSelect={vi.fn()} orientation="vertical" />,
    );
    const at = (name: string) => {
      const style = screen.getByRole("button", { name }).style;
      // Centres: tool nodes are shorter and narrower than the others.
      return {
        top: parseFloat(style.top) + parseFloat(style.height) / 2,
        left: parseFloat(style.left) + parseFloat(style.width) / 2,
      };
    };
    expect(at("Corpus step 1").top).toBeLessThan(at("Tools step 2").top);
    expect(at("Tools step 2").top).toBeLessThan(at("Model step 3").top);
    expect(at("Corpus step 1").left).toBe(at("Model step 3").left);
    expect(at("search step 4").top).toBe(at("Model step 3").top);
    expect(at("search step 4").left).toBeGreaterThan(at("Model step 3").left);
  });

  it("runs left to right by default", () => {
    const { container } = render(
      <StepGraph steps={loadRun("agentic").steps} running={false} onSelect={vi.fn()} />,
    );
    const style = (name: string) => screen.getByRole("button", { name }).style;
    expect(style("Corpus step 1").top).toBe(style("Tools step 2").top);
    expect(parseFloat(style("Tools step 2").left)).toBeGreaterThan(parseFloat(style("Corpus step 1").left));
    expect(container.querySelector("figure")).toHaveAttribute("data-orientation", "horizontal");
  });

  it("follows new steps downwards when vertical", () => {
    const { steps } = loadRun("agentic");
    const { container, rerender } = render(
      <StepGraph steps={steps.slice(0, 2)} running onSelect={vi.fn()} orientation="vertical" />,
    );
    const scroller = container.querySelector<HTMLElement>(".step-graph-scroll")!;
    let top = 0;
    Object.defineProperty(scroller, "clientHeight", { configurable: true, get: () => 300 });
    Object.defineProperty(scroller, "scrollHeight", { configurable: true, get: () => 600 });
    Object.defineProperty(scroller, "scrollTop", {
      configurable: true,
      get: () => top,
      set: (v: number) => {
        top = v;
      },
    });
    rerender(<StepGraph steps={steps.slice(0, 3)} running onSelect={vi.fn()} orientation="vertical" />);
    expect(top).toBe(600);
    expect(container.querySelector("figure")).toHaveAttribute("data-orientation", "vertical");
  });

  it("labels the branch the router did not take", () => {
    const { container } = render(
      <StepGraph steps={loadRun("auto-agent").steps} running={false} onSelect={vi.fn()} />,
    );
    expect(container.querySelector(".step-graph-ghost")).toHaveTextContent("answer");
  });
});
