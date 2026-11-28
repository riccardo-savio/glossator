import { useEffect, useState } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router";
import { listCorpora, startAsk } from "../api/client";
import type { CorpusInfo, Strategy } from "../api/types";
import { useRefreshHistory } from "../layout/Shell";
import { ErrorBanner } from "../ui/ErrorBanner";
import { CompareBar } from "./CompareBar";
import { rerunRequest } from "./rerun";
import { RunView } from "./RunView";
import { useRun } from "./useRun";

const runPath = (id: string) => `/runs/${encodeURIComponent(id)}`;

type Corpora = { kind: "ok"; corpora: CorpusInfo[] } | { kind: "error"; message: string };

// The corpora, for the profiles "Rerun with" offers.
function useCorpora(): Corpora | null {
  const [corpora, setCorpora] = useState<Corpora | null>(null);
  useEffect(() => {
    let cancelled = false;
    listCorpora().then(
      (list) => {
        if (!cancelled) setCorpora({ kind: "ok", corpora: list });
      },
      (e: unknown) => {
        if (!cancelled) {
          setCorpora({ kind: "error", message: e instanceof Error ? e.message : String(e) });
        }
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);
  return corpora;
}

function SingleRun({ runId }: { runId: string }) {
  const state = useRun(runId);
  const corpora = useCorpora();
  const navigate = useNavigate();
  const refreshHistory = useRefreshHistory();
  const request = state.detail?.request;
  const profiles =
    corpora?.kind === "ok" && request
      ? (corpora.corpora.find((c) => c.id === request.corpus_id)?.profiles ?? [])
      : undefined;

  async function rerun(strategy: Strategy, profile: string) {
    if (!request) return;
    const { run_id } = await startAsk(rerunRequest(request, strategy, profile));
    refreshHistory();
    await navigate(`${runPath(runId)}?with=${encodeURIComponent(run_id)}`);
  }

  return (
    <>
      {corpora?.kind === "error" && (
        <ErrorBanner message={`Cannot load the corpora to rerun: ${corpora.message}`} />
      )}
      <RunView key={runId} state={state} onRerun={rerun} profiles={profiles} />
    </>
  );
}

function Compare({ left, right }: { left: string; right: string }) {
  const leftState = useRun(left);
  const rightState = useRun(right);
  const navigate = useNavigate();

  // Closing a column keeps the other run open on its own.
  const column = (id: string, state: ReturnType<typeof useRun>, other: string) => (
    <div className="compare-column">
      <button
        type="button"
        className="compare-close"
        aria-label={`Close run ${id}`}
        onClick={() => void navigate(runPath(other))}
      >
        Close
      </button>
      <RunView key={id} compact state={state} />
    </div>
  );

  return (
    <section className="run-compare">
      <h1>Compare runs</h1>
      <CompareBar left={leftState} right={rightState} />
      <div className="compare-columns">
        {column(left, leftState, right)}
        {column(right, rightState, left)}
      </div>
    </section>
  );
}

// `/runs/:runId` shows one run; `?with=<other>` puts the other run beside it.
export function RunPage() {
  const { runId = "" } = useParams();
  const [params] = useSearchParams();
  const other = params.get("with");
  return other ? <Compare left={runId} right={other} /> : <SingleRun runId={runId} />;
}
