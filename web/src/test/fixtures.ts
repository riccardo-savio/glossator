// Typed access to the fixtures generated from the real API. JSON imports infer
// `(string | number)[][]` instead of tuples, so each goes through `unknown`.
import type { ChunkOut, CorpusInfo, RunDetail, RunSummary } from "../api/types";
import agentic from "../fixtures/runs/agentic.json";
import autoAgent from "../fixtures/runs/auto-agent.json";
import autoAnswer from "../fixtures/runs/auto-answer.json";
import error from "../fixtures/runs/error.json";
import hybrid from "../fixtures/runs/hybrid.json";
import rerank from "../fixtures/runs/rerank.json";
import chunkJson from "../fixtures/chunk.json";
import corporaJson from "../fixtures/corpora.json";
import runsJson from "../fixtures/runs.json";

const RUNS = {
  hybrid,
  rerank,
  agentic,
  "auto-answer": autoAnswer,
  "auto-agent": autoAgent,
  error,
};

export type RunFixture = keyof typeof RUNS;

export function loadRun(name: RunFixture): RunDetail {
  return RUNS[name] as unknown as RunDetail;
}

export function corpora(): CorpusInfo[] {
  return corporaJson as unknown as CorpusInfo[];
}

export function runs(): RunSummary[] {
  return runsJson as unknown as RunSummary[];
}

export function chunk(): ChunkOut {
  return chunkJson as unknown as ChunkOut;
}
