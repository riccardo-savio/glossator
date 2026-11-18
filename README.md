# kiwi

kiwi is a durable agentic RAG engine built on [DBOS](https://docs.dbos.dev) and a single
[ParadeDB](https://www.paradedb.com) Postgres instance. Ingestion and question answering run
as resumable workflows: if the process dies mid-run, the next start picks up from the last
completed step instead of redoing (and re-paying for) the work. Hybrid retrieval (dense
vectors + BM25, fused with RRF) and citations verified against the retrieved context come
from the same database. The first corpora are EU legal acts (GDPR, AI Act).

Status: work in progress. Plan 1 (foundations) is what you see here; see the Roadmap.

## Quickstart

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), Docker.

```bash
uv sync
docker compose up -d              # ParadeDB on localhost:5432
cp .env.example .env              # then edit the model endpoints
uv run kiwi db init               # create the schema, check EMBED_DIM

uv run kiwi corpus create gdpr --name "GDPR" --lang it
uv run kiwi corpus create aiact --name "AI Act" --lang it
uv run kiwi ingest gdpr eurlex:32016R0679
uv run kiwi ingest aiact eurlex:32024R1689

uv run kiwi ask gdpr "Quali sono le basi giuridiche del trattamento?"
uv run kiwi ask aiact "Quali sistemi sono ad alto rischio secondo l'AI Act?" --json
```

`kiwi ask` prints the answer, the numbered citations with their headings, any citations
dropped because they did not point at retrieved context, and one line with tokens, model
calls and latencies. `--json` prints the full result as JSON and nothing else.
Options: `--strategy hybrid|dense`, `--top-k N`.

If EUR-Lex blocks the download, save the act's HTML from the EUR-Lex site and ingest it
from disk: `kiwi ingest gdpr file:/path/to/act.html`.

Cross-reference extraction and chunk headings ("Considerando", "paragrafo") currently
support Italian EUR-Lex texts only, so use `--lang it`. Ask questions in the corpus
language: BM25 uses the corpus language's stemmer.

After any interruption (a crash or Ctrl-C), run `kiwi ingest --recover-only` before
starting new ingests: it finishes the workflows left pending and exits non-zero if any of
them failed.

## Configuration

See `.env.example`; every variable is documented there.

- The chat model needs an OpenAI-compatible endpoint with tool calling and structured
  output. The embedding endpoint must return vectors of exactly `EMBED_DIM` dimensions.
  `EMBED_DIM` is fixed when the schema is created; a mismatch is an error, not a migration.
- API keys may be empty for local endpoints such as Ollama.
- Run one kiwi process per database at a time. DBOS identifies the executor by a shared id,
  so a second concurrent process can re-run the first one's in-flight workflows.

## Layout

```
src/kiwi/
  cli.py          Typer CLI (db, corpus, ingest, ask)
  workflows/      DBOS runtime, durable ingestion and ask workflows
  strategies/     retrieval strategies (dense, hybrid)
  store/          repository, dense/BM25 search, RRF fusion
  sources/        EUR-Lex and file sources
  parsing/        EUR-Lex HTML parsing, cross-reference extraction
  inference/      OpenAI-compatible chat and embedding clients
  db/             connection and migrations
tests/            unit tests and Docker-based integration tests (fakes, no network)
```

## Tests

```bash
uv run pytest        # integration tests start ParadeDB with testcontainers (Docker needed)
uv run ruff check
```

CI uses fakes only: no credentials and no calls to inference endpoints.

## Roadmap

- Plan 2: agentic retrieval strategy, runs inspection, MCP server, HTTP + SSE API.
- Plan 3: contextual retrieval, reranker, evaluation harness, OpenTelemetry.

## License

kiwi's code is MIT licensed. The `paradedb/paradedb` image used for the database ships
`pg_search`, which is AGPL licensed; it runs as a separate service and is not part of kiwi.
