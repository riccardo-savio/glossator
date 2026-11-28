import { useEffect, useState } from "react";
import { useNavigate } from "react-router";
import { listCorpora } from "../api/client";
import type { CorpusInfo } from "../api/types";
import { useRefreshHistory } from "../layout/Shell";
import { ErrorBanner } from "../ui/ErrorBanner";
import { AskForm } from "./AskForm";

type Corpora = { kind: "ok"; corpora: CorpusInfo[] } | { kind: "error"; message: string };

export function AskPage() {
  const [loaded, setLoaded] = useState<Corpora | null>(null);
  const navigate = useNavigate();
  const refreshHistory = useRefreshHistory();

  useEffect(() => {
    let cancelled = false;
    listCorpora().then(
      (corpora) => {
        if (!cancelled) setLoaded({ kind: "ok", corpora });
      },
      (e: unknown) => {
        if (!cancelled) setLoaded({ kind: "error", message: e instanceof Error ? e.message : String(e) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <section className="ask-page">
      <h1>New question</h1>
      {loaded === null && <p className="hint">Loading corpora…</p>}
      {loaded?.kind === "error" && <ErrorBanner message={loaded.message} />}
      {loaded?.kind === "ok" && (
        <AskForm
          corpora={loaded.corpora}
          onStarted={(runId) => {
            refreshHistory();
            void navigate(`/runs/${encodeURIComponent(runId)}`);
          }}
        />
      )}
    </section>
  );
}
