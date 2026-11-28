import type { AskRequest } from "../api/types";

// The defaults of AskRequest (src/glossa/strategies/base.py), except the strategy: the UI
// starts from `auto`. The form always sends every field, so the request is explicit.
export const DEFAULT_ASK: Omit<AskRequest, "question" | "corpus_id" | "profile"> = {
  strategy: "auto",
  top_k: 8,
  max_steps: 8,
  max_tokens: 100000,
  answer_format: "prose",
};
