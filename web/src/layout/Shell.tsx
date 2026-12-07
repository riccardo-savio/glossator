import { createContext, useCallback, useContext, useState } from "react";
import { Link, Outlet, useMatch } from "react-router";
import { History } from "../history/History";

const RefreshHistory = createContext<() => void>(() => {});

// Called after a new ask, so the run shows up in the history without waiting for the poll.
export function useRefreshHistory(): () => void {
  return useContext(RefreshHistory);
}

export function Shell() {
  const [refreshKey, setRefreshKey] = useState(0);
  const refreshHistory = useCallback(() => setRefreshKey((k) => k + 1), []);
  const runId = useMatch("/runs/:runId")?.params.runId;
  return (
    <RefreshHistory.Provider value={refreshHistory}>
      <div className="shell">
        <aside className="sidebar">
          <header className="brand">
            <Link to="/">glossator</Link>
            <Link to="/" className="new-question">
              New question
            </Link>
          </header>
          <History selectedRunId={runId} refreshKey={refreshKey} />
        </aside>
        <main className="content">
          <Outlet />
        </main>
      </div>
    </RefreshHistory.Provider>
  );
}
