import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { AskResult, RunDetail } from "../api/types";
import { loadRun } from "../test/fixtures";
import { Answer } from "./Answer";

function withResult(patch: Partial<AskResult>): RunDetail {
  const d = loadRun("agentic");
  return { ...d, result: { ...d.result!, ...patch } };
}

describe("Answer", () => {
  it("renders numbered citations as buttons that open the chunk", async () => {
    const detail = loadRun("agentic");
    const onOpenChunk = vi.fn();
    render(<Answer detail={detail} onOpenChunk={onOpenChunk} />);
    const first = detail.result!.citations[0]!;
    await userEvent.click(screen.getByRole("button", { name: `[1] ${first.heading}` }));
    expect(onOpenChunk).toHaveBeenCalledWith(first.chunk_id, first.heading);
    expect(screen.queryByText(/Dropped citations/)).toBeNull();
    expect(screen.queryByText(/Budget exhausted/)).toBeNull();
  });

  it("shows dropped citations and budget exhaustion", () => {
    render(
      <Answer
        detail={withResult({ dropped_citations: ["a", "b"], budget_exhausted: true })}
        onOpenChunk={vi.fn()}
      />,
    );
    expect(screen.getByText("Dropped citations (not in the retrieved context): a, b")).toBeTruthy();
    expect(screen.getByText("Budget exhausted, the answer may be incomplete.")).toBeTruthy();
  });

  it.each(["CANCELLED", "MAX_RECOVERY_ATTEMPTS_EXCEEDED", "ERROR"])(
    "says how a %s run without a result ended",
    (status) => {
      const detail: RunDetail = { ...loadRun("error"), status, error: null, result: null };
      render(<Answer detail={detail} onOpenChunk={vi.fn()} />);
      expect(screen.getByText(`Run ended with status ${status}.`)).toBeTruthy();
    },
  );

  it("shows the error for a failed run", () => {
    const detail = loadRun("error");
    render(<Answer detail={detail} onOpenChunk={vi.fn()} />);
    expect(screen.getByText(detail.error!)).toBeTruthy();
  });

  it("renders nothing without a result", () => {
    const { container } = render(
      <Answer detail={{ ...loadRun("agentic"), status: "PENDING", result: null }} onOpenChunk={vi.fn()} />,
    );
    expect(container.innerHTML).toBe("");
  });

  it("renders markup in the answer as text", () => {
    const { container } = render(
      <Answer detail={withResult({ answer: "<b>x</b>\nline" })} onOpenChunk={vi.fn()} />,
    );
    expect(container.querySelector("b")).toBeNull();
    expect(container.querySelector(".answer-text")?.textContent).toBe("<b>x</b>\nline");
  });
});
