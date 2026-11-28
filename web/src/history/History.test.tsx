import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";
import * as client from "../api/client";
import type { RunSummary } from "../api/types";
import { runs } from "../test/fixtures";
import { History, HISTORY_LIMIT, HISTORY_REFRESH_MS } from "./History";

let listRuns: MockInstance<typeof client.listRuns>;

beforeEach(() => {
  listRuns = vi.spyOn(client, "listRuns");
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

function renderHistory(selectedRunId?: string) {
  return render(
    <MemoryRouter>
      <History selectedRunId={selectedRunId} />
    </MemoryRouter>,
  );
}

const evalRun: RunSummary = { ...runs()[0]!, run_id: "e:q1:auto:plain", question: "eval question" };

describe("History", () => {
  it("hides eval runs by default and shows them when asked", async () => {
    listRuns.mockImplementation(async ({ excludeEval }) =>
      excludeEval ? runs() : [evalRun, ...runs()],
    );
    renderHistory();
    await screen.findAllByRole("link");
    expect(listRuns).toHaveBeenLastCalledWith({ limit: HISTORY_LIMIT, excludeEval: true });
    expect(screen.queryByText("eval question")).toBeNull();
    await userEvent.click(screen.getByRole("checkbox", { name: "Show eval runs" }));
    expect(await screen.findByText("eval question")).toBeTruthy();
    expect(listRuns).toHaveBeenLastCalledWith({ limit: 50, excludeEval: false });
  });

  it("links each run to its page", async () => {
    listRuns.mockResolvedValue([evalRun, ...runs()]);
    renderHistory(runs()[1]!.run_id);
    const links = await screen.findAllByRole("link");
    expect(links).toHaveLength(runs().length + 1);
    expect(links[0]).toHaveAttribute("href", "/runs/e%3Aq1%3Aauto%3Aplain");
    const second = runs()[1]!;
    expect(links[2]).toHaveAttribute("href", `/runs/${second.run_id}`);
    expect(links[2]).toHaveAttribute("aria-current", "page");
    expect(links[1]).not.toHaveAttribute("aria-current");
    expect(links[2]).toHaveTextContent(second.strategy);
    expect(links[2]).toHaveTextContent(second.question);
    expect(links[2]).toHaveTextContent(second.status);
    expect(links[2]?.querySelector("time")).toHaveTextContent(/^\d\d:\d\d$/);
  });

  it("keeps the last list and shows the error when a refresh fails", async () => {
    vi.useFakeTimers();
    listRuns
      .mockResolvedValueOnce(runs())
      .mockRejectedValueOnce(new client.ApiError(503, "database unavailable"))
      .mockResolvedValue(runs().slice(0, 1));
    renderHistory();
    await act(async () => {});
    expect(screen.getAllByRole("link")).toHaveLength(runs().length);
    expect(screen.queryByRole("alert")).toBeNull();

    await act(() => vi.advanceTimersByTimeAsync(HISTORY_REFRESH_MS));
    expect(screen.getByRole("alert")).toHaveTextContent("database unavailable");
    expect(screen.getAllByRole("link")).toHaveLength(runs().length);

    await act(() => vi.advanceTimersByTimeAsync(HISTORY_REFRESH_MS));
    expect(listRuns).toHaveBeenCalledTimes(3);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getAllByRole("link")).toHaveLength(1);
  });
});
