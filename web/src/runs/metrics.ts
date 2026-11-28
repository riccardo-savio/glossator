import type { AskResult } from "../api/types";

export function formatMs(ms: number): string {
  const rounded = Math.round(ms);
  if (rounded < 1000) return `${rounded} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function formatTokens(n: number): string {
  return n.toLocaleString("en-US");
}

export function totalLatencyMs(r: AskResult): number {
  return Object.values(r.timings_ms).reduce((a, b) => a + b, 0);
}

export function formatUsage(r: AskResult): string {
  const { prompt_tokens, completion_tokens, calls } = r.usage;
  return [
    `${formatTokens(prompt_tokens)} tok in`,
    `${formatTokens(completion_tokens)} tok out`,
    `${calls} ${calls === 1 ? "model call" : "model calls"}`,
    formatMs(totalLatencyMs(r)),
  ].join(" · ");
}
