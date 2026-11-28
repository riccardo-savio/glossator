import { useEffect, useState } from "react";
import { Link } from "react-router";
import { listRuns } from "../api/client";
import type { RunSummary } from "../api/types";
import { ErrorBanner } from "../ui/ErrorBanner";

export const HISTORY_REFRESH_MS = 5000;
export const HISTORY_LIMIT = 50;

type StatusKind = "ok" | "error" | "cancelled" | "running";

// The `data-status` of a `.run-status`: the color (and pulse) of a run status.
export function statusKind(status: string): StatusKind {
  if (status === "SUCCESS") return "ok";
  if (status === "CANCELLED") return "cancelled";
  if (status === "ERROR" || status === "MAX_RECOVERY_ATTEMPTS_EXCEEDED") return "error";
  return "running";
}

const GLYPH: Record<StatusKind, string> = { ok: "✓", error: "✗", cancelled: "–", running: "●" };

// Local wall-clock time, so it reads like the clock on the user's screen; runs
// of earlier days also show the date.
function when(iso: string): string {
  const d = new Date(iso);
  const pad = (n: number) => String(n).padStart(2, "0");
  const time = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  if (d.toDateString() === new Date().toDateString()) return time;
  const day = d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
  return `${day} ${time}`;
}

function fullDateTime(iso: string): string {
  return new Date(iso).toLocaleString("en-US");
}

interface Props {
  selectedRunId?: string;
  // Changing it refetches at once (a new ask), then polling resumes.
  refreshKey?: number;
}

export function History({ selectedRunId, refreshKey = 0 }: Props) {
  const [showEval, setShowEval] = useState(false);
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    // The next poll starts after the previous one settles, so a slow backend never
    // piles up requests.
    const poll = () => {
      listRuns({ limit: HISTORY_LIMIT, excludeEval: !showEval })
        .then(
          (list) => {
            if (cancelled) return;
            setRuns(list);
            setError(null);
          },
          (e: unknown) => {
            if (!cancelled) setError(e instanceof Error ? e.message : String(e));
          },
        )
        .finally(() => {
          if (!cancelled) timer = setTimeout(poll, HISTORY_REFRESH_MS);
        });
    };
    poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [showEval, refreshKey]);

  return (
    <nav className="history" aria-label="Run history">
      <div className="history-head">
        <h2>Runs</h2>
        <label className="toggle">
          <input
            type="checkbox"
            checked={showEval}
            onChange={(e) => setShowEval(e.target.checked)}
          />
          Show eval runs
        </label>
      </div>
      {error !== null && <ErrorBanner message={error} />}
      {runs !== null && runs.length === 0 && <p className="hint">No runs yet.</p>}
      {runs !== null && runs.length > 0 && (
        <ol className="history-list">
          {runs.map((r) => {
            const kind = statusKind(r.status);
            return (
              <li key={r.run_id}>
                <Link
                  to={`/runs/${encodeURIComponent(r.run_id)}`}
                  aria-current={r.run_id === selectedRunId ? "page" : undefined}
                  title={r.question}
                >
                  <span className="run-status" data-status={kind} title={r.status}>
                    <span aria-hidden="true">{GLYPH[kind]}</span>
                    <span className="visually-hidden">{r.status}</span>
                  </span>
                  <time className="run-time" dateTime={r.created_at} title={fullDateTime(r.created_at)}>
                    {when(r.created_at)}
                  </time>
                  <span className="run-strategy">{r.strategy}</span>
                  <span className="run-question">{r.question}</span>
                </Link>
              </li>
            );
          })}
        </ol>
      )}
    </nav>
  );
}
