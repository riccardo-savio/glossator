import { useEffect, useReducer, useState } from "react";
import { ApiError, getRun, runEventsUrl } from "../api/client";
import { isTerminal, type RunDetail, type RunStep } from "../api/types";
import {
  initialRunState,
  MAX_SSE_ERRORS,
  POLL_FALLBACK_MS,
  runReducer,
  STALE_MS,
  type RunAction,
  type RunState,
} from "./runState";

// State tagged with the run it belongs to, so a run switch never shows (or
// merges into) the previous run's state.
interface Tagged {
  runId: string;
  state: RunState;
}
interface TaggedAction {
  runId: string;
  action: RunAction;
}

function taggedReducer(t: Tagged, { runId, action }: TaggedAction): Tagged {
  const base = t.runId === runId ? t.state : initialRunState;
  return { runId, state: runReducer(base, action) };
}

function parseEvent<T>(e: Event): T | null {
  try {
    return JSON.parse((e as MessageEvent<string>).data) as T;
  } catch {
    return null;
  }
}

export function useRun(runId: string): RunState & { stale: boolean; elapsedMs: number } {
  const [tagged, dispatch] = useReducer(taggedReducer, {
    runId,
    state: initialRunState,
  });
  const [now, setNow] = useState(() => Date.now());
  const state = tagged.runId === runId ? tagged.state : initialRunState;
  const terminal = state.status !== null && isTerminal(state.status);

  useEffect(() => {
    let closed = false;
    let source: EventSource | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const ctrl = new AbortController();
    const send = (action: RunAction) => {
      if (!closed) dispatch({ runId, action });
    };

    // Fetches the run, retrying every POLL_FALLBACK_MS on failure (not on 404).
    // With `thenStream`, a non-terminal run opens the stream once loaded;
    // otherwise it keeps polling until the run is terminal.
    const load = (delay: number, thenStream: boolean) => {
      const run = () => {
        getRun(runId, ctrl.signal).then(
          (detail) => {
            if (closed) return;
            send({ type: "loaded", detail, now: Date.now() });
            if (isTerminal(detail.status)) return;
            if (thenStream) stream();
            else load(POLL_FALLBACK_MS, false);
          },
          (e: unknown) => {
            if (closed || (e instanceof DOMException && e.name === "AbortError")) return;
            if (e instanceof ApiError && e.status === 404) {
              send({ type: "notFound" });
              return;
            }
            send({ type: "failed", message: e instanceof Error ? e.message : String(e) });
            load(POLL_FALLBACK_MS, thenStream);
          },
        );
      };
      if (delay === 0) run();
      else timer = setTimeout(run, delay);
    };

    const stream = () => {
      let errors = 0;
      const es = new EventSource(runEventsUrl(runId));
      source = es;
      es.addEventListener("step", (e) => {
        errors = 0;
        const step = parseEvent<RunStep>(e);
        if (step) send({ type: "step", step, now: Date.now() });
        else send({ type: "failed", message: "Malformed step event" });
      });
      es.addEventListener("done", (e) => {
        errors = 0;
        const detail = parseEvent<RunDetail>(e);
        if (!detail) {
          send({ type: "failed", message: "Malformed done event" });
          return;
        }
        send({ type: "done", detail, now: Date.now() });
        es.close();
      });
      es.addEventListener("open", () => {
        errors = 0;
      });
      es.addEventListener("error", () => {
        errors += 1;
        // CLOSED: the browser gave up for good (non-event-stream response) and
        // will not retry, so no further error would ever come.
        if (es.readyState === EventSource.CLOSED || errors >= MAX_SSE_ERRORS) {
          es.close();
          load(POLL_FALLBACK_MS, false);
        }
      });
    };

    load(0, true);

    return () => {
      closed = true;
      ctrl.abort();
      source?.close();
      if (timer !== null) clearTimeout(timer);
    };
  }, [runId]);

  useEffect(() => {
    if (terminal) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [terminal, runId]);

  const created = state.detail ? Date.parse(state.detail.created_at) : NaN;
  return {
    ...state,
    stale: !terminal && state.detail !== null && now - state.lastProgressAt > STALE_MS,
    elapsedMs: Number.isNaN(created) ? 0 : Math.max(0, now - created),
  };
}
