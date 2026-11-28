import { describe, expect, it } from "vitest";
import { loadRun } from "../test/fixtures";
import { initialRunState, runReducer } from "./runState";

const detail = loadRun("hybrid");
const [s0, s1, s2] = detail.steps;

describe("runReducer", () => {
  it("ignores a step it already has", () => {
    const a = runReducer(initialRunState, { type: "step", step: s0!, now: 1 });
    const b = runReducer(a, { type: "step", step: s0!, now: 2 });
    expect(b).toBe(a);
    expect(b.lastProgressAt).toBe(1);
  });

  it("keeps steps ordered by index when they arrive out of order", () => {
    let s = initialRunState;
    for (const step of [s2!, s0!, s1!]) s = runReducer(s, { type: "step", step, now: 5 });
    expect(s.steps.map((x) => x.index)).toEqual([s0!.index, s1!.index, s2!.index]);
    expect(s.lastProgressAt).toBe(5);
  });

  it("replaces steps with the final detail on done", () => {
    const partial = runReducer(initialRunState, { type: "step", step: s0!, now: 1 });
    const s = runReducer(partial, { type: "done", detail, now: 9 });
    expect(s.steps).toEqual(detail.steps);
    expect(s.status).toBe(detail.status);
    expect(s.detail).toBe(detail);
    expect(s.lastProgressAt).toBe(9);
  });

  it("does not count a poll without new steps as progress", () => {
    const pending = { ...detail, status: "PENDING", steps: [s0!] };
    const a = runReducer(initialRunState, { type: "loaded", detail: pending, now: 1 });
    const b = runReducer(a, { type: "loaded", detail: pending, now: 50 });
    expect(b.lastProgressAt).toBe(1);
  });
});
