import { describe, expect, it } from "vitest";
import type { AskRequest, Route, Strategy } from "../api/types";
import { loadRun } from "../test/fixtures";
import { defaultRerunStrategy, rerunRequest } from "./rerun";

describe("rerun", () => {
  it.each<[Strategy, Route | null, Strategy]>([
    ["dense", null, "hybrid"],
    ["hybrid", null, "agentic"],
    ["hybrid+rerank", null, "agentic"],
    ["agentic", null, "auto"],
    ["auto", "answer", "agentic"],
    ["auto", "agent", "hybrid"],
    ["auto", null, "hybrid"],
    ["long-context", null, "auto"],
  ])("%s (%s) → %s", (strategy, route, expected) => {
    expect(defaultRerunStrategy(strategy, route)).toBe(expected);
  });

  it("keeps question, corpus and every parameter", () => {
    const req: AskRequest = {
      ...loadRun("hybrid").request,
      top_k: 5,
      max_steps: 12,
      max_tokens: 20000,
      answer_format: "short",
    };
    expect(rerunRequest(req, "agentic", "contextual")).toEqual({
      question: req.question,
      corpus_id: req.corpus_id,
      strategy: "agentic",
      profile: "contextual",
      top_k: 5,
      max_steps: 12,
      max_tokens: 20000,
      answer_format: "short",
    });
  });
});
