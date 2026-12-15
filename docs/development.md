# Development

Back to the [README](../README.md).

## Layout

```
src/glossator/
  cli.py          Typer CLI (db, corpus, ingest, ask, runs, eval, mcp, serve)
  telemetry.py    OpenTelemetry setup and GenAI spans
  mcp_server.py   MCP server (ask, search, list_corpora tools)
  http_api.py     HTTP API (ask, runs, SSE step stream)
  agent/          agent prompt and tools (search, read_section, follow_reference, answer)
  routing.py      router of the auto strategy (chat and System One backends)
  runs.py         run inspection from DBOS checkpoints
  eval/           eval datasets, metrics, LLM judge, the durable eval workflow and its store
  workflows/      DBOS runtime, durable ingest and ask workflows, the agentic loop (agentic.py)
  contextual.py   LLM-written chunk contexts (the contextual index profile)
  strategies/     dense, hybrid and hybrid+rerank retrieval strategies (auto searches like hybrid)
  store/          repository, dense/BM25 search, RRF fusion, section tree and references
  sources/        EUR-Lex, file and HotpotQA sources
  parsing/        EUR-Lex and HotpotQA parsing, cross-reference extraction
  inference/      OpenAI-compatible chat and embedding clients, local and remote rerankers
  db/             connection and migrations
web/              web UI (React + TypeScript), built into web/dist and served under /ui/
tests/            unit tests and Docker-based integration tests (fakes, no network)
```

## Tests

```bash
uv run pytest        # integration tests start ParadeDB with testcontainers (Docker needed)
uv run ruff check
```

CI uses fakes only: no credentials and no calls to inference endpoints.

## Roadmap

- Plan 2 (done): agentic retrieval strategy, run inspection, MCP server, HTTP + SSE API.
- Plan 3 (done): contextual retrieval, reranker, evaluation harness, OpenTelemetry, the
  reviewed question set and its results.
- Plan 4 (done): the `auto` strategy (router with `chat` and `systemone` backends, agent
  seeded with the search results), section-id citations of the agent, on-premises Qwen.

