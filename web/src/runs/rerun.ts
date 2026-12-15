import type { AskRequest, Route, Strategy } from "../api/types";

// The strategy "Rerun with" proposes: one step up in retrieval effort, and for `auto` the
// path the router did not take.
export function defaultRerunStrategy(strategy: Strategy, route: Route | null): Strategy {
  switch (strategy) {
    case "dense":
      return "hybrid";
    case "hybrid":
    case "hybrid+rerank":
      return "agentic";
    case "agentic":
    case "long-context":
      return "auto";
    case "auto":
      return route === "answer" ? "agentic" : "hybrid";
  }
}

// Same question, corpus and parameters; only the strategy and the profile change.
export function rerunRequest(req: AskRequest, strategy: Strategy, profile: string): AskRequest {
  return { ...req, strategy, profile };
}
