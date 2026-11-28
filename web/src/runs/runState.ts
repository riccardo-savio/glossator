import type { RunDetail, RunStep } from "../api/types";

export const STALE_MS = 180_000;
export const POLL_FALLBACK_MS = 2000;
export const MAX_SSE_ERRORS = 3;

export interface RunState {
  detail: RunDetail | null;
  steps: RunStep[];
  status: string | null;
  lastProgressAt: number;
  notFound: boolean;
  error: string | null;
}

export const initialRunState: RunState = {
  detail: null,
  steps: [],
  status: null,
  lastProgressAt: 0,
  notFound: false,
  error: null,
};

export type RunAction =
  | { type: "loaded"; detail: RunDetail; now: number }
  | { type: "step"; step: RunStep; now: number }
  | { type: "done"; detail: RunDetail; now: number }
  | { type: "notFound" }
  | { type: "failed"; message: string };

export function runReducer(s: RunState, a: RunAction): RunState {
  switch (a.type) {
    case "loaded": {
      // A poll that brings nothing new is not progress.
      const progressed = s.detail === null || a.detail.steps.length > s.steps.length;
      return {
        ...s,
        detail: a.detail,
        steps: a.detail.steps,
        status: a.detail.status,
        lastProgressAt: progressed ? a.now : s.lastProgressAt,
        notFound: false,
        error: null,
      };
    }
    case "done":
      return {
        ...s,
        detail: a.detail,
        steps: a.detail.steps,
        status: a.detail.status,
        lastProgressAt: a.now,
        notFound: false,
        error: null,
      };
    case "step": {
      if (s.steps.some((x) => x.index === a.step.index)) return s;
      return {
        ...s,
        steps: [...s.steps, a.step].sort((x, y) => x.index - y.index),
        lastProgressAt: a.now,
      };
    }
    case "notFound":
      return { ...s, notFound: true };
    case "failed":
      return { ...s, error: a.message };
  }
}
