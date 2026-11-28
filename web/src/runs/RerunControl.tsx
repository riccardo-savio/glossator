import { useState, type FormEvent } from "react";
import type { ProfileInfo, RunDetail, Strategy } from "../api/types";
import { STRATEGIES } from "../ask/askDefaults";
import { ErrorBanner } from "../ui/ErrorBanner";
import { defaultRerunStrategy } from "./rerun";

export type Rerun = (strategy: Strategy, profile: string) => Promise<void>;

interface Props {
  detail: RunDetail;
  // The profiles of the run's corpus; only those with chunks are offered.
  profiles: ProfileInfo[];
  // Rejects with the error to show when the new run cannot start.
  onRerun: Rerun;
}

export function RerunControl({ detail, profiles, onRerun }: Props) {
  const { request } = detail;
  const [strategy, setStrategy] = useState<Strategy>(() =>
    defaultRerunStrategy(request.strategy, detail.result?.route?.route ?? null),
  );
  const indexed = profiles.filter((p) => p.chunks > 0);
  const [profileChoice, setProfileChoice] = useState(request.profile);
  // The run's own profile may have lost its chunks since: fall back to the first indexed one.
  const profile = indexed.some((p) => p.name === profileChoice)
    ? profileChoice
    : (indexed[0]?.name ?? "");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (submitting || profile === "") return;
    setSubmitting(true);
    setError(null);
    try {
      await onRerun(strategy, profile);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSubmitting(false);
    }
  }

  return (
    <form className="rerun" onSubmit={submit}>
      <span className="rerun-title">Rerun with</span>
      <label className="field">
        <span>Strategy</span>
        <select value={strategy} onChange={(e) => setStrategy(e.target.value as Strategy)}>
          {STRATEGIES.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Profile</span>
        <select value={profile} onChange={(e) => setProfileChoice(e.target.value)}>
          {indexed.map((p) => (
            <option key={p.name} value={p.name}>
              {p.name}
            </option>
          ))}
        </select>
      </label>
      <button type="submit" className="primary" disabled={submitting || profile === ""}>
        {submitting ? "Rerunning…" : "Rerun"}
      </button>
      {indexed.length === 0 && (
        <p className="hint">No profile of corpus {request.corpus_id} has chunks.</p>
      )}
      {error !== null && <ErrorBanner message={error} />}
    </form>
  );
}
