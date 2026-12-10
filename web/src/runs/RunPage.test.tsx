import { act, cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";
import { routes } from "../App";
import * as client from "../api/client";
import type { RunDetail } from "../api/types";
import { FakeEventSource } from "../test/fakeEventSource";
import { corpora, loadRun, runs } from "../test/fixtures";
import { resetPanesForTests, WIDE_QUERY } from "./panes";
import { STALE_MS } from "./runState";

const hybrid = loadRun("hybrid");
const agentic = loadRun("agentic");
const running = (d: RunDetail): RunDetail => ({
  ...d,
  status: "PENDING",
  result: null,
  steps: d.steps.slice(0, 1),
});

// A wide screen: the side-by-side media query matches, every other query (reduced motion) not.
function wide() {
  window.matchMedia = ((query: string) => ({
    media: query,
    matches: query === WIDE_QUERY,
    addEventListener: () => {},
    removeEventListener: () => {},
  })) as unknown as typeof window.matchMedia;
}

const panes = () => [...document.querySelectorAll(".run-panes")].map((e) => e.getAttribute("data-layout"));
const graph = () => document.querySelector("figure.step-graph");

let getRun: MockInstance<typeof client.getRun>;
let listRuns: MockInstance<typeof client.listRuns>;

// Serves each run by id; an unknown id is a 404, like the API.
function serve(...details: RunDetail[]) {
  getRun.mockImplementation((id) => {
    const d = details.find((x) => x.run_id === id);
    return d ? Promise.resolve(d) : Promise.reject(new client.ApiError(404, "Run not found"));
  });
}

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}

const runPath = (id: string, withId?: string) =>
  `/runs/${encodeURIComponent(id)}` + (withId ? `?with=${encodeURIComponent(withId)}` : "");

const main = () => within(screen.getByRole("main"));

beforeEach(() => {
  localStorage.clear();
  resetPanesForTests();
  FakeEventSource.install();
  getRun = vi.spyOn(client, "getRun");
  listRuns = vi.spyOn(client, "listRuns").mockResolvedValue(runs());
  vi.spyOn(client, "listCorpora").mockResolvedValue(corpora());
});

afterEach(() => {
  delete (window as { matchMedia?: unknown }).matchMedia;
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("RunPage", () => {
  it("reruns the question and opens both runs side by side", async () => {
    const request = { ...hybrid.request, strategy: "hybrid+rerank" as const };
    serve(hybrid, { ...agentic, run_id: "new-run", request });
    const startAsk = vi.spyOn(client, "startAsk").mockResolvedValue({ run_id: "new-run" });
    const router = renderAt(runPath(hybrid.run_id));

    const strategy = await main().findByLabelText("Strategy");
    expect(strategy).toHaveValue("agentic");
    expect(main().getByLabelText("Profile")).toHaveValue("plain");
    await userEvent.selectOptions(strategy, "hybrid+rerank");
    const before = listRuns.mock.calls.length;
    await userEvent.click(main().getByRole("button", { name: "Rerun" }));

    expect(startAsk).toHaveBeenCalledWith({ ...request, profile: "plain" });
    expect(router.state.location.pathname).toBe(runPath(hybrid.run_id));
    expect(router.state.location.search).toBe("?with=new-run");
    expect(listRuns.mock.calls.length).toBeGreaterThan(before);
    expect(await main().findByRole("heading", { name: "new-run" })).toBeTruthy();
    expect(main().getByRole("heading", { name: hybrid.run_id })).toBeTruthy();
    expect(main().getByRole("table", { name: "Comparison" })).toBeTruthy();
    expect(main().queryByRole("button", { name: "Rerun" })).toBeNull();
  });

  it("shows the error when the rerun cannot start", async () => {
    serve(hybrid);
    vi.spyOn(client, "startAsk").mockRejectedValue(new client.ApiError(422, "unknown profile"));
    const router = renderAt(runPath(hybrid.run_id));
    await userEvent.click(await main().findByRole("button", { name: "Rerun" }));
    expect(await main().findByRole("alert")).toHaveTextContent("unknown profile");
    expect(router.state.location.search).toBe("");
  });

  it("compares finished runs and shows the status of a running one", async () => {
    const measured: RunDetail = {
      ...hybrid,
      result: {
        ...hybrid.result!,
        usage: { prompt_tokens: 1400, completion_tokens: 321, calls: 3 },
        timings_ms: { retrieve: 40, generate: 1160 },
      },
    };
    serve(measured, running(agentic));
    renderAt(runPath(hybrid.run_id, agentic.run_id));

    const table = await main().findByRole("table", { name: "Comparison" });
    const [, left, right] = within(table).getAllByRole("row");
    expect(await within(right!).findByText("PENDING")).toBeTruthy();
    await within(left!).findByText("1,400");
    // tokens in, tokens out, model calls, latency = sum of timings_ms
    expect(within(left!).getAllByRole("cell").map((c) => c.textContent)).toEqual([
      "1,400",
      "321",
      "3",
      "1.2 s",
    ]);
    expect(within(left!).getByRole("rowheader")).toHaveTextContent("hybrid · plain");
    expect(within(right!).getByRole("rowheader")).toHaveTextContent("agentic · plain");
    expect(main().getAllByText(/Running…/)).toHaveLength(1);
  });

  it("closes either column", async () => {
    serve(hybrid, agentic);
    const router = renderAt(runPath(hybrid.run_id, agentic.run_id));

    const closeRight = await main().findByRole("button", { name: `Close run ${agentic.run_id}` });
    await userEvent.click(closeRight);
    expect(router.state.location.pathname).toBe(runPath(hybrid.run_id));
    expect(router.state.location.search).toBe("");
    expect(await main().findByRole("heading", { name: hybrid.run_id })).toBeTruthy();
    expect(main().queryByRole("table", { name: "Comparison" })).toBeNull();

    await act(() => router.navigate(runPath(hybrid.run_id, agentic.run_id)));
    const closeLeft = await main().findByRole("button", { name: `Close run ${hybrid.run_id}` });
    await userEvent.click(closeLeft);
    expect(router.state.location.pathname).toBe(runPath(agentic.run_id));
    expect(router.state.location.search).toBe("");
  });

  it("opens a step from the graph", async () => {
    const scrolled: Element[] = [];
    Element.prototype.scrollIntoView = function (this: Element) {
      scrolled.push(this);
    };
    serve(agentic);
    renderAt(runPath(agentic.run_id));
    await userEvent.click(await main().findByRole("button", { name: "search step 4" }));
    expect(main().getByRole("button", { name: "Collapse Tool step 4" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
    expect(scrolled).toHaveLength(1);
    expect(scrolled[0]).toHaveAttribute("data-step-index", "4");
    delete (Element.prototype as { scrollIntoView?: unknown }).scrollIntoView;
  });

  it("opens the step in the clicked comparison column only", async () => {
    serve(hybrid, { ...hybrid, run_id: "other-run" });
    renderAt(runPath(hybrid.run_id, "other-run"));
    await main().findByRole("heading", { name: "other-run" });
    const [first] = await main().findAllByRole("button", { name: "Retrieve step 2" });
    await userEvent.click(first!);
    expect(main().getAllByRole("button", { name: "Collapse Retrieve step 2" })).toHaveLength(1);
    expect(main().getAllByRole("button", { name: "Expand Retrieve step 2" })).toHaveLength(1);
  });

  it("shows the graph beside the steps on a wide screen", async () => {
    wide();
    serve(agentic);
    renderAt(runPath(agentic.run_id));
    await main().findByRole("button", { name: "search step 4" });
    expect(panes()).toEqual(["side"]);
    expect(graph()).toHaveAttribute("data-orientation", "vertical");
  });

  it("stacks the graph above the steps on a narrow screen", async () => {
    serve(agentic);
    renderAt(runPath(agentic.run_id));
    await main().findByRole("button", { name: "search step 4" });
    expect(panes()).toEqual(["stacked"]);
    expect(graph()).toHaveAttribute("data-orientation", "horizontal");
  });

  it("hides and shows each pane", async () => {
    wide();
    serve(agentic);
    renderAt(runPath(agentic.run_id));
    const graphToggle = await main().findByRole("button", { name: "Graph" });
    const stepsToggle = main().getByRole("button", { name: "Steps" });
    expect(graphToggle).toHaveAttribute("aria-pressed", "true");

    await userEvent.click(graphToggle);
    expect(graph()).toBeNull();
    expect(graphToggle).toHaveAttribute("aria-pressed", "false");
    expect(stepsToggle).toBeDisabled();

    await userEvent.click(graphToggle);
    expect(graph()).not.toBeNull();
    await userEvent.click(stepsToggle);
    expect(document.querySelector("ol.steps")).toBeNull();
    expect(graph()).toHaveAttribute("data-orientation", "horizontal");
    expect(graphToggle).toBeDisabled();
  });

  it("remembers the choice across runs", async () => {
    wide();
    serve(agentic, hybrid);
    renderAt(runPath(agentic.run_id));
    await userEvent.click(await main().findByRole("button", { name: "Steps" }));
    cleanup();
    resetPanesForTests(); // read the choice back from storage, as after a reload
    renderAt(runPath(hybrid.run_id));
    expect(await main().findByRole("button", { name: "Steps" })).toHaveAttribute("aria-pressed", "false");
    expect(document.querySelector("ol.steps")).toBeNull();
  });

  it("stacks in the comparison view and shares the choice", async () => {
    wide();
    serve(hybrid, { ...hybrid, run_id: "other-run" });
    renderAt(runPath(hybrid.run_id, "other-run"));
    await main().findByRole("heading", { name: "other-run" });
    await main().findAllByRole("button", { name: "Retrieve step 2" });
    expect(panes()).toEqual(["stacked", "stacked"]);
    await userEvent.click(main().getAllByRole("button", { name: "Graph" })[0]!);
    expect(graph()).toBeNull();
    expect(main().getAllByRole("button", { name: "Graph" })[1]).toHaveAttribute("aria-pressed", "false");
  });

  it("opens a step from the graph beside the list", async () => {
    wide();
    serve(agentic);
    renderAt(runPath(agentic.run_id));
    await userEvent.click(await main().findByRole("button", { name: "search step 4" }));
    expect(main().getByRole("button", { name: "Collapse Tool step 4" })).toBeInTheDocument();
  });

  it("shows the steps again when a node is clicked with the list hidden", async () => {
    wide();
    serve(agentic);
    renderAt(runPath(agentic.run_id));
    await userEvent.click(await main().findByRole("button", { name: "Steps" }));
    expect(document.querySelector("ol.steps")).toBeNull();
    await userEvent.click(main().getByRole("button", { name: "search step 4" }));
    expect(main().getByRole("button", { name: "Steps" })).toHaveAttribute("aria-pressed", "true");
    expect(main().getByRole("button", { name: "Collapse Tool step 4" })).toBeInTheDocument();
  });

  it("keeps open rows when the graph is hidden", async () => {
    wide();
    serve(agentic);
    renderAt(runPath(agentic.run_id));
    await userEvent.click(await main().findByRole("button", { name: "Expand Tool step 4" }));
    await userEvent.click(main().getByRole("button", { name: "Graph" }));
    await userEvent.click(main().getByRole("button", { name: "Graph" }));
    expect(main().getByRole("button", { name: "Collapse Tool step 4" })).toBeInTheDocument();
  });

  it("opens a run whose id has colons", async () => {
    serve({ ...hybrid, run_id: "e:q1:auto:plain" });
    renderAt("/runs/e%3Aq1%3Aauto%3Aplain");
    expect(await main().findByRole("heading", { name: "e:q1:auto:plain" })).toBeTruthy();
    expect(getRun).toHaveBeenCalledWith("e:q1:auto:plain", expect.anything());
  });

  it("says when a run does not exist", async () => {
    serve();
    renderAt(runPath("missing"));
    expect(await main().findByText("Run not found.")).toBeTruthy();
    expect(main().getByRole("link", { name: "Ask a new question" })).toHaveAttribute("href", "/");
  });

  it("warns when a running run makes no progress for 3 minutes", async () => {
    vi.useFakeTimers();
    serve(running(hybrid));
    renderAt(runPath(hybrid.run_id));
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(FakeEventSource.open).toHaveLength(1);
    expect(main().getByText(/^Running…/)).toBeTruthy();
    expect(main().queryByRole("button", { name: "Rerun" })).toBeNull();

    await act(() => vi.advanceTimersByTimeAsync(STALE_MS + 1000));
    expect(
      main().getByText(
        'No progress for 3 min. If the glossator process stopped, restarting "glossator serve" resumes the run.',
      ),
    ).toBeTruthy();
    expect(main().queryByText(/^Running…/)).toBeNull();
  });
});
