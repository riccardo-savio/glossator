import { formatMs, formatTokens, totalLatencyMs } from "./metrics";
import type { RunState } from "./runState";

type Side = Pick<RunState, "detail" | "notFound">;

function SideRow({ side: { detail, notFound } }: { side: Side }) {
  if (detail === null) {
    return (
      <tr>
        <th scope="row">…</th>
        <td colSpan={4} className="compare-status">
          {notFound ? "Not found" : "Loading…"}
        </td>
      </tr>
    );
  }
  const { request, result } = detail;
  return (
    <tr>
      <th scope="row" title={detail.run_id}>
        {request.strategy} · {request.profile}
      </th>
      {result === null ? (
        // Running, or ended without a result (ERROR, CANCELLED, …): the status instead.
        <td colSpan={4} className="compare-status">
          {detail.status}
        </td>
      ) : (
        <>
          <td>{formatTokens(result.usage.prompt_tokens)}</td>
          <td>{formatTokens(result.usage.completion_tokens)}</td>
          <td>{result.usage.calls}</td>
          <td>{formatMs(totalLatencyMs(result))}</td>
        </>
      )}
    </tr>
  );
}

// Tokens, model calls and latency (sum of timings_ms, as in the eval report) of two runs.
export function CompareBar({ left, right }: { left: Side; right: Side }) {
  return (
    <table className="compare-bar">
      <caption className="visually-hidden">Comparison</caption>
      <thead>
        <tr>
          <th scope="col">Run</th>
          <th scope="col">Tokens in</th>
          <th scope="col">Tokens out</th>
          <th scope="col">Model calls</th>
          <th scope="col">Latency</th>
        </tr>
      </thead>
      <tbody>
        <SideRow side={left} />
        <SideRow side={right} />
      </tbody>
    </table>
  );
}
