# glossator

**Durable agentic RAG: a small model decides when the agent is worth it.**

[![CI](https://github.com/riccardo-savio/glossator/actions/workflows/ci.yml/badge.svg)](https://github.com/riccardo-savio/glossator/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

glossator answers questions over document collections with verified citations. A fast hybrid
search answers the easy questions; a tool-calling agent takes the ones that need several
hops; a small classifier decides which is which. Every model call, tool call and routing
decision is a checkpointed step of a [DBOS](https://docs.dbos.dev) workflow in the same
[ParadeDB](https://www.paradedb.com) Postgres that holds the index, so a run killed halfway
resumes where it stopped. The first corpora are EU legal acts (GDPR, AI Act); HotpotQA is the
public benchmark.

![A run in the web UI: the router sends a multi-hop HotpotQA question to the agent, which reads and searches until it can answer](docs/assets/run-agent.png)

<sub>An `auto` run: the router (wald-4b) finds the search results insufficient and hands the
question to the agent. Every node of the graph is a checkpointed step.</sub>

## Why: System 1 and System 2

Plain RAG is cheap and fast, but it misses questions whose answer is spread across documents
that cross-reference each other. An agent that searches, reads and follows references gets
them right, at about five times the input tokens, on every question, the easy ones included.

glossator's `auto` strategy runs the hybrid search first. A router (the System 1) looks at
the results and at the references they cite but did not bring, and decides: answer now, or
hand over to the agent (the System 2), which starts from those results. The router can be a
chat model or a small classifier: System One `wald-4b`, which runs on CPU.

| strategy | EU law: correct | HotpotQA: F1 | input tokens on the answering model, vs. the agent |
|---|---|---|---|
| hybrid RAG | 0.80 | 0.74 | 20–21% |
| agent, always | 0.98 | 0.83 | 100% |
| **auto, wald-4b router** | **0.96** | **0.86** | **60–64%** |
| whole corpus in context | 1.00 | 0.84 | 14–23× |

The model that answers (Qwen 3.8 27B, on a GPU) reads 36–40% fewer input tokens than when the
agent takes every question, and the median latency drops 22% on HotpotQA (3.6 s against
4.6 s) and 7–14% on EU law. The classifier reads tokens too, on CPU: counted together, `auto`
reads more input tokens than the agent. The saving is GPU time, moved to cheaper hardware.

And the usual objection, "just put everything in a long context window"? Measured too. Qwen
reads the whole act (105k–175k tokens) on every question and gets all 50 EU-law answers
right; on HotpotQA it scores below `auto` (F1 0.84). It costs 14–23 times the agent's input
tokens, and a third of its EU-law answers make claims their own citations do not support
(faithful 0.66, against 0.94 for `auto`): the answer draws on more of the act than it cites.
Where a reader checks the citations, retrieval still earns its place.

## Results

![Answer quality against input tokens on the answering model (log scale), for hybrid RAG, the agent, auto with two routers and the whole corpus in context, on EU law and HotpotQA](docs/assets/results.svg)

- **Datasets.** 50 reviewed questions on the GDPR and the AI Act (Italian; half of them need
  two articles linked by a cross-reference), scored by an LLM judge; the first 100 HotpotQA
  questions (distractor, validation), scored by exact match and F1.
- **Runs.** Five retrieval strategies (dense, hybrid, hybrid+rerank, agentic, auto) on two
  index profiles, 2100 runs, then the whole corpus in context, 150 runs: each one a durable
  run you can open in the UI.
- **Caveats.** With 50 questions, one question is 0.02. The router's threshold (0.4) was
  chosen on these same questions; the router prompt and the agent were tuned on a separate
  HotpotQA slice. The judge is the answering model, so absolute correctness is optimistic;
  the comparison is what counts.

Full tables, the router's missed and wasted agent runs, and the first round with `gpt-5-mini`:
[docs/results.md](docs/results.md). How they are produced: [docs/evaluation.md](docs/evaluation.md).

## Durable by design

- **Every run is a workflow.** Ingestion, questions and whole evaluations run as DBOS
  workflows; each retrieval, routing decision, model turn and tool call is a checkpointed
  step in Postgres.
- **Crash, restart, resume.** Kill the process mid-run and the next start picks up from the
  last completed step. Model calls already checkpointed are not repeated, so they are not paid
  twice; an evaluation of hundreds of runs survives a crash the same way.
- **Measured overhead.** Median checkpointing cost per run: 59–98 ms for the fixed pipelines,
  179–282 ms for the agent, 240–335 ms for `auto`: about 2% of the latency on EU law and 6–7%
  on HotpotQA.
- **The checkpoints are the trace.** The web UI's graph and step list, `glossator runs show`
  and the live SSE stream all read the same records; OpenTelemetry spans (GenAI conventions)
  are optional.
- **One database.** ParadeDB is Postgres with pgvector and BM25 (`pg_search`): index, workflow
  state and evaluation results live together, with no separate vector store or queue.

## Architecture

```mermaid
flowchart LR
  Q([Question]) --> S
  subgraph W["DBOS workflow: every box is a checkpointed step"]
    S["Hybrid search<br/>dense + BM25, fused with RRF"] --> R{"Router<br/>wald-4b on CPU, or a chat model"}
    R -->|"the results are enough"| A["Answer from the results"]
    R -->|"something is missing"| G["Agent loop<br/>search · read_section · follow_reference"]
    A --> V["Verify citations<br/>against the retrieved context"]
    G --> V
  end
  V --> O([Answer with verified citations])
  W -.- DB[("ParadeDB Postgres<br/>chunks, vectors, BM25<br/>and workflow checkpoints")]
```

Ingestion is a workflow too: EUR-Lex acts are parsed into sections with their
cross-references, chunked, optionally given an LLM-written context ([contextual
retrieval](docs/strategies.md#contextual-retrieval)), embedded and indexed.

## What's inside

- **Six strategies:** dense, hybrid, hybrid with a cross-encoder reranker, agentic, auto, and
  the whole corpus in a long context window
  ([docs/strategies.md](docs/strategies.md)).
- **Citations verified** against what the run actually retrieved; the ones that point
  elsewhere are dropped and reported.
- **An evaluation harness:** reviewed question sets and HotpotQA, an LLM judge, EM/F1, cost
  and latency per strategy, the router's missed and wasted agent runs, all as durable runs.
- **Four interfaces:** CLI, HTTP API with server-sent events, MCP server, and a React web UI
  with live run graphs and side-by-side comparison ([docs/interfaces.md](docs/interfaces.md)).
- **Any OpenAI-compatible endpoint** for chat and embeddings, Ollama included.
- **Tested:** 482 Python tests (integration tests on a real ParadeDB via testcontainers) and
  147 web tests; CI runs with fakes only, no credentials.

## Quickstart

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), Docker; Node 24+ for the web UI.

```bash
uv sync
docker compose up -d                 # ParadeDB on localhost:5432
cp .env.example .env                 # then set the chat and embedding endpoints
uv run glossator db init

uv run glossator corpus create aiact --name "AI Act" --lang it
uv run glossator ingest aiact eurlex:32024R1689
uv run glossator ask aiact "Un sistema di identificazione biometrica remota è ad alto rischio? \
Quali obblighi ha il fornitore?"

cd web && npm ci && npm run build && cd ..
uv run glossator serve               # web UI on http://127.0.0.1:8000/ui/
```

More (HotpotQA, writing evaluation questions, recovery after a crash):
[docs/getting-started.md](docs/getting-started.md).

## Documentation

| page | what it covers |
|---|---|
| [Getting started](docs/getting-started.md) | install, corpora, asking, HotpotQA, drafting evaluation questions |
| [Retrieval strategies](docs/strategies.md) | agentic retrieval, the `auto` strategy and its routers, contextual retrieval, reranking, long context |
| [Evaluation](docs/evaluation.md) | `glossator eval run` and its reports |
| [Results](docs/results.md) | both evaluation rounds, every table |
| [Interfaces](docs/interfaces.md) | MCP server, HTTP API, web UI |
| [Operations](docs/operations.md) | inspecting and recovering runs, tracing, configuration |
| [Development](docs/development.md) | code layout, tests, roadmap |

## License

glossator's code is MIT licensed. The `paradedb/paradedb` image used for the database ships
`pg_search`, which is AGPL licensed; it runs as a separate service and is not part of glossator.
