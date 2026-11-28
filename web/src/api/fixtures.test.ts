import { describe, expect, it } from "vitest";
import { chunk, corpora, loadRun, runs } from "../test/fixtures";
import { isTerminal } from "./types";

const NAMES = ["hybrid", "rerank", "agentic", "auto-answer", "auto-agent", "error"] as const;

describe("fixtures", () => {
  it.each(NAMES)("%s is a typed run detail", (name) => {
    const run = loadRun(name);
    expect(typeof run.run_id).toBe("string");
    expect(typeof run.status).toBe("string");
    expect(typeof run.created_at).toBe("string");
    expect(Array.isArray(run.steps)).toBe(true);
    for (const step of run.steps) {
      expect(typeof step.index).toBe("number");
      expect(typeof step.name).toBe("string");
      expect(typeof step.ok).toBe("boolean");
      expect(typeof step.summary).toBe("string");
    }
    if (run.result !== null) {
      expect(typeof run.result.answer).toBe("string");
      expect(Array.isArray(run.result.citations)).toBe(true);
      expect(typeof run.result.usage.calls).toBe("number");
      expect(typeof run.result.timings_ms).toBe("object");
    }
  });

  it("error.json is a terminal ERROR run", () => {
    const run = loadRun("error");
    expect(run.status).toBe("ERROR");
    expect(isTerminal(run.status)).toBe(true);
    expect(run.result).toBeNull();
  });

  it("lists have the promised shape", () => {
    expect(corpora()[0]?.profiles[0]?.chunks).toEqual(expect.any(Number));
    expect(runs()[0]?.question).toEqual(expect.any(String));
    expect(chunk().heading).toEqual(expect.any(String));
  });

  it("isTerminal mirrors the backend", () => {
    expect(isTerminal("SUCCESS")).toBe(true);
    expect(isTerminal("PENDING")).toBe(false);
  });
});
