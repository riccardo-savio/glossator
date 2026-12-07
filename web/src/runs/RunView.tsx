import { useState } from "react";
import { Link } from "react-router";
import { isTerminal, type ProfileInfo } from "../api/types";
import { statusKind } from "../history/History";
import { ErrorBanner } from "../ui/ErrorBanner";
import { Answer } from "./Answer";
import { ChunkPanel } from "./ChunkPanel";
import { formatMs } from "./metrics";
import { RerunControl, type Rerun } from "./RerunControl";
import type { OpenChunk } from "./steps/labels";
import { StepRow } from "./steps/StepRow";
import type { useRun } from "./useRun";

const STALE_NOTICE =
  'No progress for 3 min. If the glossator process stopped, restarting "glossator serve" resumes the run.';

interface Props {
  state: ReturnType<typeof useRun>;
  // A column of the comparison: a smaller heading and tighter spacing.
  compact?: boolean;
  // With `profiles` (of the run's corpus), shows "Rerun with" once the run is terminal.
  onRerun?: Rerun;
  profiles?: ProfileInfo[];
}

export function RunView({ state, compact = false, onRerun, profiles }: Props) {
  const [chunk, setChunk] = useState<{ id: string; heading: string } | null>(null);
  const openChunk: OpenChunk = (id, heading) => setChunk({ id, heading });
  const { detail, steps, status, stale, elapsedMs, notFound, error } = state;
  const className = compact ? "run-view compact" : "run-view";

  if (notFound) {
    return (
      <section className={className}>
        <p>Run not found.</p>
        <p>
          <Link to="/">Ask a new question</Link>
        </p>
      </section>
    );
  }
  if (detail === null || status === null) {
    return (
      <section className={className}>
        {error !== null ? <ErrorBanner message={error} /> : <p className="hint">Loading run…</p>}
      </section>
    );
  }

  const terminal = isTerminal(status);
  const { request } = detail;
  const Heading = compact ? "h2" : "h1";
  return (
    <section className={className}>
      <header className="run-head">
        <Heading>
          <code>{detail.run_id}</code>
        </Heading>
        <p className="run-meta">
          <span>{request.strategy}</span>
          <span>{request.profile}</span>
          <span className="run-status" data-status={statusKind(status)}>
            {status}
          </span>
          {/* Only while running: for a finished run it would be the time since it started. */}
          {!terminal && <span>{formatMs(elapsedMs)}</span>}
        </p>
      </header>
      <p className="run-question-text">{request.question}</p>
      {error !== null && <ErrorBanner message={error} />}
      <ol className="steps">
        {steps.map((s) => (
          <StepRow key={s.index} step={s} onOpenChunk={openChunk} />
        ))}
      </ol>
      {!terminal &&
        (stale ? (
          <p className="warning">{STALE_NOTICE}</p>
        ) : (
          <p className="run-running">Running… {formatMs(elapsedMs)}</p>
        ))}
      <Answer detail={detail} onOpenChunk={openChunk} />
      {chunk !== null && (
        <ChunkPanel chunkId={chunk.id} heading={chunk.heading} onClose={() => setChunk(null)} />
      )}
      {onRerun !== undefined && profiles !== undefined && terminal && (
        <RerunControl key={detail.run_id} detail={detail} profiles={profiles} onRerun={onRerun} />
      )}
    </section>
  );
}
