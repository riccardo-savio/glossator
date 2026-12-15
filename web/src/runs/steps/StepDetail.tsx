import type { ReactNode } from "react";
import type { RunStep } from "../../api/types";
import { ChunkList, isChunkRef, type ChunkRef } from "./ChunkList";
import { formatMs, formatTokens } from "../metrics";
import type { OpenChunk } from "./labels";

type Detail = Record<string, unknown>;

const isStrings = (v: unknown): v is string[] =>
  Array.isArray(v) && v.every((x) => typeof x === "string");

function chunksOf(d: Detail): ChunkRef[] | null {
  const c = d.chunks;
  return Array.isArray(c) && c.every(isChunkRef) ? c : null;
}

function StringList({ items }: { items: string[] }) {
  return (
    <ul>
      {items.map((s, i) => (
        <li key={i}>{s}</li>
      ))}
    </ul>
  );
}

const isUsage = (v: unknown): v is { prompt_tokens: number; completion_tokens: number } =>
  typeof v === "object" &&
  v !== null &&
  typeof (v as Detail).prompt_tokens === "number" &&
  typeof (v as Detail).completion_tokens === "number";

interface ToolCall {
  name: string;
  arguments: string;
}

const isToolCall = (c: unknown): c is ToolCall =>
  typeof c === "object" &&
  c !== null &&
  typeof (c as Detail).name === "string" &&
  typeof (c as Detail).arguments === "string";

// Returns null when the detail does not have the expected shape, so the caller falls
// back to raw JSON instead of throwing on older or newer runs.
function branch(step: RunStep, onOpenChunk: OpenChunk): ReactNode | null {
  const d = step.detail;
  if (typeof d.error === "string") {
    return (
      <p className="step-error" role="alert">
        {d.error}
      </p>
    );
  }
  switch (step.name) {
    case "corpus_step": {
      const c = d.corpus as Detail | undefined;
      if (!c || typeof c.id !== "string") return null;
      return (
        <p>
          {c.id} ({String(c.language)})
        </p>
      );
    }
    case "capabilities_step":
      return isStrings(d.tools) ? <StringList items={d.tools} /> : null;
    case "retrieve_step":
    case "rerank_step": {
      const chunks = chunksOf(d);
      return chunks ? <ChunkList chunks={chunks} onOpenChunk={onOpenChunk} /> : null;
    }
    case "route_signals_step":
      if (!isStrings(d.headings) || !isStrings(d.uncovered) || !isStrings(d.excerpts)) return null;
      return (
        <>
          <h4>Headings</h4>
          <StringList items={d.headings} />
          <h4>Uncovered references</h4>
          <StringList items={d.uncovered} />
          <h4>Excerpts</h4>
          <StringList items={d.excerpts} />
        </>
      );
    case "route_step":
      if (typeof d.route !== "string") return null;
      return (
        <dl>
          <dt>Router</dt>
          <dd>{typeof d.router === "string" ? d.router : "none"}</dd>
          {isUsage(d.usage) && (
            <>
              <dt>Tokens</dt>
              <dd>
                {formatTokens(d.usage.prompt_tokens)} in · {formatTokens(d.usage.completion_tokens)}{" "}
                out
              </dd>
            </>
          )}
          {typeof d.latency_ms === "number" && (
            <>
              <dt>Latency</dt>
              <dd>{formatMs(d.latency_ms)}</dd>
            </>
          )}
        </dl>
      );
    case "agent_turn_step": {
      const calls = d.tool_calls;
      if (!Array.isArray(calls) || !calls.every(isToolCall)) return null;
      if (d.content !== null && typeof d.content !== "string") return null;
      return (
        <>
          {d.content !== null && <p>{d.content}</p>}
          {calls.map((c, i) => (
            <div key={i}>
              <strong>{c.name}</strong>
              <pre>{c.arguments}</pre>
            </div>
          ))}
        </>
      );
    }
    case "tool_step": {
      if (typeof d.arguments !== "string" || typeof d.content !== "string") return null;
      const chunks = d.chunks === undefined ? [] : chunksOf(d);
      if (chunks === null) return null;
      return (
        <>
          {typeof d.name === "string" && <p className="tool-name">{d.name}</p>}
          <h4>Arguments</h4>
          <pre>{d.arguments}</pre>
          <h4>Content</h4>
          <pre>{d.content}</pre>
          {chunks.length > 0 && <ChunkList chunks={chunks} onOpenChunk={onOpenChunk} />}
        </>
      );
    }
    case "context_step":
      if (typeof d.chunks !== "number" || typeof d.estimated_tokens !== "number") return null;
      return (
        <p>
          {formatTokens(d.chunks)} chunks, about {formatTokens(d.estimated_tokens)} tokens
        </p>
      );
    case "generate_step":
    case "finalize_step":
    case "long_answer_step":
      if (typeof d.answer !== "string" || !isStrings(d.citations)) return null;
      return (
        <>
          <p>{d.answer}</p>
          <h4>Cited chunks</h4>
          <StringList items={d.citations} />
        </>
      );
    default:
      return null;
  }
}

export function StepDetail({ step, onOpenChunk }: { step: RunStep; onOpenChunk: OpenChunk }) {
  return (
    <div className="step-detail">
      {branch(step, onOpenChunk) ?? <pre>{JSON.stringify(step.detail, null, 2)}</pre>}
    </div>
  );
}
