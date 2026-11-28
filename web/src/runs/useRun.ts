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
    let pollTimer: ReturnType<typeof setTimeout> | null = null;
    const send = (action: RunAction) => {
      if (!closed) dispatch({ runId, action });
    };

    const fail = (e: unknown) => {
      if (e instanceof ApiError && e.status === 404) send({ type: "notFound" });
      else send({ type: "failed", message: e instanceof Error ? e.message : String(e) });
    };

    const poll = () => {
      pollTimer = setTimeout(() => {
        getRun(runId).then(
          (detail) => {
            if (closed) return;
            send({ type: "loaded", detail, now: Date.now() });
            if (!isTerminal(detail.status)) poll();
          },
          (e: unknown) => {
            if (closed) return;
            fail(e);
            poll();
          },
        );
      }, POLL_FALLBACK_MS);
    };

    const stream = () => {
      let errors = 0;
      const es = new EventSource(runEventsUrl(runId));
      source = es;
      es.addEventListener("step", (e) => {
        errors = 0;
        send({
          type: "step",
          step: JSON.parse((e as MessageEvent<string>).data) as RunStep,
          now: Date.now(),
        });
      });
      es.addEventListener("done", (e) => {
        errors = 0;
        send({
          type: "done",
          detail: JSON.parse((e as MessageEvent<string>).data) as RunDetail,
          now: Date.now(),
        });
        es.close();
      });
      es.addEventListener("error", () => {
        errors += 1;
        if (errors >= MAX_SSE_ERRORS) {
          es.close();
          if (!closed) poll();
        }
      });
    };

    getRun(runId).then(
      (detail) => {
        if (closed) return;
        send({ type: "loaded", detail, now: Date.now() });
        if (!isTerminal(detail.status)) stream();
      },
      (e: unknown) => {
        if (!closed) fail(e);
      },
    );

    return () => {
      closed = true;
      source?.close();
      if (pollTimer !== null) clearTimeout(pollTimer);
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
