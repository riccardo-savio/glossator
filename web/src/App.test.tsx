import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";
import * as client from "./api/client";
import { corpora, loadRun, runs } from "./test/fixtures";
import { routes } from "./App";

let listRuns: MockInstance<typeof client.listRuns>;
let listCorpora: MockInstance<typeof client.listCorpora>;

beforeEach(() => {
  listRuns = vi.spyOn(client, "listRuns").mockResolvedValue(runs());
  listCorpora = vi.spyOn(client, "listCorpora").mockResolvedValue(corpora());
});

afterEach(() => {
  vi.restoreAllMocks();
});

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(<RouterProvider router={router} />);
  return router;
}

describe("App", () => {
  it("asks, refreshes the history and opens the new run", async () => {
    vi.spyOn(client, "startAsk").mockResolvedValue({ run_id: "e:q1:auto:plain" });
    const run = { ...loadRun("hybrid"), run_id: "e:q1:auto:plain" };
    vi.spyOn(client, "getRun").mockResolvedValue(run);
    const router = renderAt("/");
    await userEvent.type(await screen.findByLabelText("Question"), "q");
    await screen.findAllByRole("link", { name: /Quando/ });
    const before = listRuns.mock.calls.length;
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(router.state.location.pathname).toBe("/runs/e%3Aq1%3Aauto%3Aplain");
    expect(await screen.findByRole("heading", { name: "e:q1:auto:plain" })).toBeTruthy();
    expect(listRuns.mock.calls.length).toBeGreaterThan(before);
  });

  it("shows the error instead of the form when the corpora cannot be loaded", async () => {
    listCorpora.mockRejectedValue(new client.ApiError(500, "database unavailable"));
    renderAt("/");
    expect(await screen.findByRole("alert")).toHaveTextContent("database unavailable");
    expect(screen.queryByLabelText("Question")).toBeNull();
  });

  it("says when a page does not exist", async () => {
    renderAt("/nowhere");
    expect(await screen.findByText("Page not found")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Ask a new question" })).toHaveAttribute("href", "/");
  });
});
