import { describe, expect, it } from "vitest";
import { formatMs, formatTokens } from "./metrics";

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
