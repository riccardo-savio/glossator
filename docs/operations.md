# Operations

Back to the [README](../README.md).

## Inspecting runs

```bash
uv run glossator runs list [--limit 20] [--json]   # recent runs: time, status, strategy, tokens, id
uv run glossator runs show <run_id> [--json]       # question, numbered steps, then the result
uv run glossator runs recover                      # finish runs left pending by a crash
```

`runs list` and `runs show` only read the DBOS tables; they never resume anything, so a run
left `PENDING` by a crash shows as such. After a crash (or Ctrl-C) run `glossator runs recover`
(the same as `glossator ingest --recover-only`): the run resumes from its last completed step,
and model calls and tool calls already checkpointed are not repeated. Runs left pending by a
different glossator version (changed workflow or agent code, or another DBOS release) are not
recovered automatically.

## Tracing

glossator emits OpenTelemetry spans that follow the GenAI semantic conventions (`chat`,
`embeddings`, `execute_tool`, plus `rerank`), nested under DBOS's own workflow and step
spans. Spans carry model names, token counts and tool names, never prompt or answer text. DBOS's own step and workflow spans, however, carry the text of an
error as their ERROR status, and an invalid-model-output error includes up to 200
characters of the model's output.
Tracing is off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set. To try it with Jaeger, started
separately (it is not part of `docker-compose.yml`, which only runs Postgres):

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one
# in .env: OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
glossator ask gdpr "..." --strategy agentic   # then open http://localhost:16686
```

## Configuration

See `.env.example`; every variable is documented there.

- The chat model needs an OpenAI-compatible endpoint with tool calling and structured
  output. The embedding endpoint must return vectors of exactly `EMBED_DIM` dimensions.
  `EMBED_DIM` is fixed when the schema is created; a mismatch is an error, not a migration.
- API keys may be empty for local endpoints such as Ollama.
- Run one glossator process per database at a time. DBOS identifies the executor by a shared id,
  so a second concurrent process can re-run the first one's in-flight workflows.

