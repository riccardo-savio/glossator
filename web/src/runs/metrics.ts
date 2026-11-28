export function formatMs(ms: number): string {
  const rounded = Math.round(ms);
  if (rounded < 1000) return `${rounded} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function formatTokens(n: number): string {
  return n.toLocaleString("en-US");
}
