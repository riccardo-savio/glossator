// Which panes of the run page are shown (the step graph, the step list). One choice for every
// run and every view on the page, kept in localStorage; never both hidden.
import { useSyncExternalStore } from "react";

export interface RunPanes {
  graph: boolean;
  steps: boolean;
}

export const PANES_KEY = "glossator.runPanes";

// Viewport width from which the run view (beside the 19rem sidebar) is about 900 px wide,
// enough for the graph and the list side by side.
export const WIDE_QUERY = "(min-width: 1200px)";

const BOTH: RunPanes = { graph: true, steps: true };

function valid(v: unknown): v is RunPanes {
  if (typeof v !== "object" || v === null) return false;
  const { graph, steps } = v as Record<string, unknown>;
  return typeof graph === "boolean" && typeof steps === "boolean" && (graph || steps);
}

function load(): RunPanes {
  try {
    const raw = localStorage.getItem(PANES_KEY);
    if (raw === null) return BOTH;
    const parsed: unknown = JSON.parse(raw);
    return valid(parsed) ? { graph: parsed.graph, steps: parsed.steps } : BOTH;
  } catch {
    // Storage disabled or a malformed value: show both.
    return BOTH;
  }
}

let current: RunPanes | null = null;
const listeners = new Set<() => void>();

function snapshot(): RunPanes {
  current ??= load();
  return current;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function setPanes(next: RunPanes): void {
  if (!valid(next)) return;
  current = { graph: next.graph, steps: next.steps };
  try {
    localStorage.setItem(PANES_KEY, JSON.stringify(current));
  } catch {
    // Not persisted, but the choice still holds for this page.
  }
  listeners.forEach((l) => l());
}

export function useRunPanes(): [RunPanes, (next: RunPanes) => void] {
  return [useSyncExternalStore(subscribe, snapshot), setPanes];
}

export function resetPanesForTests(): void {
  current = null;
}
