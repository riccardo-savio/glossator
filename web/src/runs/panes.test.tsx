import { act, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { PANES_KEY, resetPanesForTests, useRunPanes, type RunPanes } from "./panes";

let setters: ((p: RunPanes) => void)[] = [];

function Probe({ id }: { id: string }) {
  const [panes, setPanes] = useRunPanes();
  setters.push(setPanes);
  return <p data-testid={id}>{`${panes.graph}/${panes.steps}`}</p>;
}

const shown = (id = "a") => screen.getByTestId(id).textContent;
const set = (p: RunPanes) => act(() => setters[setters.length - 1](p));

beforeEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
  resetPanesForTests();
  setters = [];
});

describe("useRunPanes", () => {
  it("defaults to both panes", () => {
    render(<Probe id="a" />);
    expect(shown()).toBe("true/true");
  });

  it("reads a stored choice", () => {
    localStorage.setItem(PANES_KEY, JSON.stringify({ graph: false, steps: true }));
    render(<Probe id="a" />);
    expect(shown()).toBe("false/true");
  });

  it("falls back on an invalid value", () => {
    for (const bad of ["nope", JSON.stringify({ graph: "x", steps: true }), JSON.stringify({ graph: false, steps: false })]) {
      resetPanesForTests();
      localStorage.setItem(PANES_KEY, bad);
      const { unmount } = render(<Probe id="a" />);
      expect(shown()).toBe("true/true");
      unmount();
    }
  });

  it("persists and shares a change", () => {
    render(
      <>
        <Probe id="a" />
        <Probe id="b" />
      </>,
    );
    set({ graph: false, steps: true });
    expect(shown("a")).toBe("false/true");
    expect(shown("b")).toBe("false/true");
    expect(JSON.parse(localStorage.getItem(PANES_KEY)!)).toEqual({ graph: false, steps: true });
  });

  it("refuses to hide both", () => {
    render(<Probe id="a" />);
    set({ graph: false, steps: false });
    expect(shown()).toBe("true/true");
  });

  it("keeps working when storage throws", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("denied");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("denied");
    });
    render(<Probe id="a" />);
    expect(shown()).toBe("true/true");
    set({ graph: true, steps: false });
    expect(shown()).toBe("true/false");
  });
});
