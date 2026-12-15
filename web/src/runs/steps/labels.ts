const LABELS: Record<string, string> = {
  corpus_step: "Corpus",
  capabilities_step: "Tools",
  retrieve_step: "Retrieve",
  rerank_step: "Rerank",
  route_signals_step: "Route signals",
  route_step: "Route",
  agent_turn_step: "Model",
  tool_step: "Tool",
  generate_step: "Generate",
  finalize_step: "Finalize",
  context_step: "Context",
  long_answer_step: "Generate",
};

export function stepLabel(name: string): string {
  return Object.hasOwn(LABELS, name) ? LABELS[name] : name;
}

export type OpenChunk = (chunkId: string, heading: string) => void;
