# Interfaces

Back to the [README](../README.md).

## MCP server

`glossator mcp` serves glossator to MCP clients over stdio. To use it from Claude Code:

```bash
claude mcp add glossator -- uv --directory /path/to/glossator run glossator mcp
```

Tools:

- `list_corpora` lists the corpora (`id`, `name`, `language`);
- `search(corpus_id, query, mode, k)` returns the best chunks (`hybrid`, `dense` or `keyword`;
  `k` 1 to 50) without generating an answer;
- `ask(corpus_id, question, strategy, max_steps, profile)` answers with verified citations; the
  default `auto` strategy hands the question to the agent when the search alone is not enough.
  With `long-context` the result's `retrieved` list is empty and `context_chunks` gives how
  many chunks were in the context, so the caller's context does not fill with chunk ids.

Like the CLI, the server reads `.env` from its working directory and runs `ask` as a durable
run. Errors such as an unknown corpus come back as tool errors; the server keeps running.
While `glossator mcp` is running, do not run `glossator ask`, `glossator ingest` or `glossator runs recover`
from other terminals: they launch DBOS and take over in-flight runs, repeating model
calls. `glossator runs list|show`, `db init` and `corpus create` are safe.

## HTTP API

`glossator serve` starts the HTTP API on `127.0.0.1:8000` (`--host`, `--port`). There is no
authentication, so keep it on localhost. `POST /ask` returns a run id immediately; poll the run
or stream its steps.

```bash
uv run glossator serve

curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Quando serve il consenso?", "corpus_id": "gdpr"}'   # strategy: auto
# {"run_id": "..."}

curl -s localhost:8000/runs/<run_id>          # status, steps and result
curl -s 'localhost:8000/runs?limit=5'         # recent runs
curl -N localhost:8000/runs/<run_id>/events   # live steps over SSE
curl -s localhost:8000/corpora                # corpora with their indexed profiles and chunk counts
curl -s localhost:8000/chunks/<chunk_id>      # one chunk by id (404 if unknown)
curl -s 'localhost:8000/runs?exclude_eval=true'  # recent runs without the eval queue's
```

The web UI is served under `/ui/` (`/` redirects there). It is built from `web/`
(`npm ci && npm run build`) into `web/dist`; set `GLOSSATOR_WEB_DIR` to serve another build.
Without a build `/ui/` answers 503.

The event stream emits one `step` event per completed step, then a `done` event with the full
run, then closes. On a finished run it replays all steps and `done` at once. An unknown corpus
or run is a 404 with `{"detail": "..."}`; an invalid body is a 422.

While `glossator serve` is running, do not run `glossator ask`, `glossator ingest` or `glossator runs recover`
from other terminals: they launch DBOS and take over in-flight runs, repeating model
calls. `glossator runs list|show`, `db init` and `corpus create` are safe.

## Web UI

A single-page UI (React and TypeScript, in `web/`) served by `glossator serve` under `/ui/`. It
talks to the [HTTP API](#http-api) and has the same constraints: no authentication, so keep it
on localhost, and do not run `glossator ask`, `glossator ingest` or `glossator runs recover` from other
terminals while `serve` is running.

```bash
cd web && npm ci && npm run build   # builds into web/dist
cd .. && uv run glossator serve        # then open http://127.0.0.1:8000/ui/
```

Set `GLOSSATOR_WEB_DIR` to serve another build directory. Without a build `/ui/` answers 503.

The UI shows:

- an ask form (corpus, question, strategy);
- the run as a live step timeline: the route decision of `auto` and the agent's tool calls,
  as the steps complete;
- beside the timeline, a graph of the same steps: the router's fork, the agent's model turns
  with the tools they call; clicking a node opens that step. Graph and steps can each be
  hidden (the choice is remembered); in the comparison and on narrow screens the graph sits
  above the steps;
- the answer with its verified citations, the dropped ones, and the cost; clicking a citation
  shows the chunk text;
- the run history, with a toggle to show the eval queue's runs;
- "Rerun with" another strategy, and a side-by-side comparison of the two runs.

![The same AI Act question with hybrid and auto side by side: hybrid cannot say what the provider must do, auto hands the question to the agent](assets/compare.png)

For development, run `glossator serve` in one terminal and the Vite dev server in another. Vite
proxies `/ask`, `/runs`, `/corpora` and `/chunks` to `127.0.0.1:8000`:

```bash
cd web && npm ci && npm run dev    # http://localhost:5173/ui/
cd web && npm run lint && npm run typecheck && npm test   # checks
```

