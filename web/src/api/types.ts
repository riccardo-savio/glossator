// Mirrors the Pydantic models of the glossator HTTP API (src/glossator/http_api.py, runs.py,
// answer.py, routing.py, strategies/base.py, inference/base.py).

export type Strategy = "dense" | "hybrid" | "hybrid+rerank" | "agentic" | "long-context" | "auto";
export type AnswerFormat = "prose" | "short";
export type Route = "answer" | "agent";

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  calls: number;
}

export interface Citation {
  chunk_id: string;
  heading: string;
}

export interface RouteInfo {
  route: Route;
  reason: string;
  p_agent: number | null;
  usage: Usage;
  latency_ms: number;
  router: string | null;
}

export interface AskResult {
  run_id: string;
  answer: string;
  citations: Citation[];
  dropped_citations: string[];
  retrieved: [string, number][];
  usage: Usage;
  timings_ms: Record<string, number>;
  steps: number;
  budget_exhausted: boolean;
  route: RouteInfo | null;
}

export interface AskRequest {
  question: string;
  corpus_id: string;
  strategy: Strategy;
  profile: string;
  top_k: number;
  max_steps: number;
  max_tokens: number;
  answer_format: AnswerFormat;
}

export interface RunStep {
  index: number;
  name: string;
  ok: boolean;
  summary: string;
  usage: Usage | null;
  latency_ms: number | null;
  detail: Record<string, unknown>;
}

export interface RunSummary {
  run_id: string;
  status: string;
  created_at: string;
  corpus_id: string;
  strategy: string;
  question: string;
  usage: Usage | null;
}

export interface RunDetail {
  run_id: string;
  status: string;
  created_at: string;
  request: AskRequest;
  result: AskResult | null;
  error: string | null;
  steps: RunStep[];
}

export interface ProfileInfo {
  name: string;
  chunks: number;
}

export interface CorpusInfo {
  id: string;
  name: string;
  language: string;
  profiles: ProfileInfo[];
}

export interface ChunkOut {
  id: string;
  corpus_id: string;
  profile: string;
  heading: string;
  text: string;
  context: string | null;
}

// mirrors TERMINAL in src/glossator/runs.py
export const TERMINAL_STATUSES: ReadonlySet<string> = new Set([
  "SUCCESS",
  "ERROR",
  "CANCELLED",
  "MAX_RECOVERY_ATTEMPTS_EXCEEDED",
]);

export function isTerminal(status: string): boolean {
  return TERMINAL_STATUSES.has(status);
}
