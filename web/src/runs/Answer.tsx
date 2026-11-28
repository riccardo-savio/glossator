import { isTerminal, type RunDetail } from "../api/types";
import { formatUsage } from "./metrics";
import type { OpenChunk } from "./steps/labels";

interface Props {
  detail: RunDetail;
  onOpenChunk: OpenChunk;
}

export function Answer({ detail, onOpenChunk }: Props) {
  const r = detail.result;
  if (!r) {
    if (!isTerminal(detail.status)) return null;
    return (
      <section className="answer">
        <p className="error">{detail.error ?? `Run ended with status ${detail.status}.`}</p>
      </section>
    );
  }
  return (
    <section className="answer">
      <p className="answer-text">{r.answer}</p>
      {r.citations.length > 0 && (
        <ol className="citations">
          {r.citations.map((c, i) => (
            <li key={c.chunk_id}>
              <button type="button" onClick={() => onOpenChunk(c.chunk_id, c.heading)}>
                [{i + 1}] {c.heading}
              </button>
            </li>
          ))}
        </ol>
      )}
      {r.dropped_citations.length > 0 && (
        <p className="dropped">
          Dropped citations (not in the retrieved context): {r.dropped_citations.join(", ")}
        </p>
      )}
      {r.budget_exhausted && <p className="warning">Budget exhausted, the answer may be incomplete.</p>}
      <p className="usage">{formatUsage(r)}</p>
    </section>
  );
}
