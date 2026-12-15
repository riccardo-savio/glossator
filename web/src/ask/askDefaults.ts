import type { AskRequest, CorpusInfo, ProfileInfo, Strategy } from "../api/types";

export const STRATEGIES: Strategy[] = [
  "auto",
  "dense",
  "hybrid",
  "hybrid+rerank",
  "agentic",
  "long-context",
];

// Only a profile with chunks can answer a question.
export const indexedProfiles = (c: CorpusInfo): ProfileInfo[] =>
  c.profiles.filter((p) => p.chunks > 0);

// The defaults of AskRequest (src/glossator/strategies/base.py), except the strategy: the UI
// starts from `auto`. The form always sends every field, so the request is explicit.
export const DEFAULT_ASK: Omit<AskRequest, "question" | "corpus_id" | "profile"> = {
  strategy: "auto",
  top_k: 8,
  max_steps: 8,
  max_tokens: 100000,
  answer_format: "prose",
};
