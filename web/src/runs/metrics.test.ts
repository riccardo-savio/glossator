import { describe, expect, it } from "vitest";
import type { AskResult } from "../api/types";
import { loadRun } from "../test/fixtures";
import { formatMs, formatTokens, formatUsage, totalLatencyMs } from "./metrics";

describe("formatMs", () => {
  it.each([
    [0.05, "0 ms"],
    [120, "120 ms"],
    [119.6, "120 ms"],
    [999, "999 ms"],
    [999.4, "999 ms"],
    [999.6, "1.0 s"],
    [1000, "1.0 s"],
    [12900, "12.9 s"],
  ])("formats %s as %s", (ms, expected) => {
    expect(formatMs(ms)).toBe(expected);
  });
});

describe("formatTokens", () => {
  it.each([
    [0, "0"],
    [999, "999"],
    [1234, "1,234"],
    [1234567, "1,234,567"],
  ])("formats %s as %s", (n, expected) => {
    expect(formatTokens(n)).toBe(expected);
  });
});

const result: AskResult = {
  ...loadRun("agentic").result!,
  usage: { prompt_tokens: 10181, completion_tokens: 1290, calls: 5 },
  timings_ms: { retrieve: 900, generate: 12000 },
};

describe("totalLatencyMs", () => {
  it("sums timings_ms", () => {
    expect(totalLatencyMs(result)).toBe(12900);
    expect(totalLatencyMs({ ...result, timings_ms: {} })).toBe(0);
  });
});

describe("formatUsage", () => {
  it("joins tokens, calls and latency", () => {
    expect(formatUsage(result)).toBe("10,181 tok in · 1,290 tok out · 5 model calls · 12.9 s");
  });

  it("uses the singular for one model call", () => {
    const one = { ...result, usage: { ...result.usage, calls: 1 } };
    expect(formatUsage(one)).toContain("1 model call · ");
  });
});
