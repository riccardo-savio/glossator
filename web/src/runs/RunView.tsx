import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { isTerminal, type ProfileInfo } from "../api/types";
import { statusKind } from "../history/History";
import { ErrorBanner } from "../ui/ErrorBanner";
import { Answer } from "./Answer";
import { ChunkPanel } from "./ChunkPanel";
import { StepGraph } from "./graph/StepGraph";
import { useRunPanes, WIDE_QUERY } from "./panes";
import { useMediaQuery } from "../ui/useMediaQuery";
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
  const runId = detail?.run_id ?? null;
  // Open step rows, keyed by run so that another run starts with all rows closed.
  const [open, setOpen] = useState<{ runId: string | null; steps: ReadonlySet<number> }>({
    runId,
    steps: new Set(),
  });
  const openSteps = open.runId === runId ? open.steps : new Set<number>();
  // The step to scroll to once its row has expanded (set by the graph, read after render).
  const scrollTo = useRef<number | null>(null);
  const sectionRef = useRef<HTMLElement>(null);
  const [panes, setPanes] = useRunPanes();
  const wide = useMediaQuery(WIDE_QUERY);

  const toggleStep = (index: number) => {
    const next = new Set(openSteps);
    if (next.has(index)) next.delete(index);
    else next.add(index);
    setOpen({ runId, steps: next });
  };
  const selectStep = (index: number) => {
    // A click on the graph opens the step in the list, so a hidden list comes back.
    if (!panes.steps) setPanes({ ...panes, steps: true });
    setOpen({ runId, steps: new Set(openSteps).add(index) });
    scrollTo.current = index;
  };

  // Scrolls after the row has expanded; the query stays inside this view, so the two columns
  // of a comparison do not reach into each other.
  useEffect(() => {
    if (scrollTo.current === null) return;
    const row = sectionRef.current?.querySelector(`[data-step-index="${scrollTo.current}"]`);
    scrollTo.current = null;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    row?.scrollIntoView?.({ block: "nearest", behavior: reduce ? "auto" : "smooth" });
  });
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
  // Side by side only with room for both: not in a comparison column, not on a narrow screen.
  const side = !compact && wide && panes.graph && panes.steps;
  const Heading = compact ? "h2" : "h1";
  return (
    <section className={className} ref={sectionRef}>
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
      <div className="run-panes-toolbar" role="group" aria-label="Show">
        {(["graph", "steps"] as const).map((pane) => {
          const only = panes[pane] && !panes[pane === "graph" ? "steps" : "graph"];
          return (
            <button
              key={pane}
              type="button"
              aria-pressed={panes[pane]}
              disabled={only}
              title={only ? "At least one pane stays visible" : undefined}
              onClick={() => setPanes({ ...panes, [pane]: !panes[pane] })}
            >
              {pane === "graph" ? "Graph" : "Steps"}
            </button>
          );
        })}
      </div>
      <div className="run-panes" data-layout={side ? "side" : "stacked"}>
        {panes.graph && (
          <div className="run-panes-graph">
            <StepGraph
              steps={steps}
              running={!terminal}
              onSelect={selectStep}
              orientation={side ? "vertical" : "horizontal"}
            />
          </div>
        )}
        {panes.steps && (
          <ol className="steps">
            {steps.map((s) => (
              <StepRow
                key={s.index}
                step={s}
                onOpenChunk={openChunk}
                open={openSteps.has(s.index)}
                onToggle={() => toggleStep(s.index)}
              />
            ))}
          </ol>
        )}
      </div>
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
