# Getting started

Back to the [README](../README.md).

Requirements: Python 3.13+, [uv](https://docs.astral.sh/uv/), Docker. Node 24+ is needed only
to build the web UI.

```bash
uv sync
docker compose up -d              # ParadeDB on localhost:5432
cp .env.example .env              # then edit the model endpoints
uv run glossator db init               # create the schema, check EMBED_DIM

uv run glossator corpus create gdpr --name "GDPR" --lang it
uv run glossator corpus create aiact --name "AI Act" --lang it
uv run glossator ingest gdpr eurlex:32016R0679
uv run glossator ingest aiact eurlex:32024R1689

uv run glossator ask gdpr "Quali sono le basi giuridiche del trattamento?"
uv run glossator ask aiact "Quali sistemi sono ad alto rischio secondo l'AI Act?" --json
```

`glossator ask` uses the `auto` strategy unless told otherwise (see [Auto strategy](strategies.md#auto-strategy)): it prints
the route it took and why, then the answer, the numbered citations with their headings, any citations
dropped because they did not point at retrieved context, and one line with tokens, model
calls and latencies. `--json` prints the full result as JSON and nothing else.
Options: `--strategy auto|hybrid|hybrid+rerank|dense|agentic|long-context` (default `auto`), `--top-k N`, `--max-steps N`, `--max-tokens N`.
Every ask is a durable run: `glossator ask` prints `run <run_id>` and one line per completed step
on stderr while it works, so stdout stays clean for the answer (or for `--json`).

If EUR-Lex blocks the download, save the act's HTML from the EUR-Lex site and ingest it
from disk: `glossator ingest gdpr file:/path/to/act.html`.

To try the engine on a multi-hop QA benchmark instead of legal text, ingest the first
questions of HotpotQA (distractor, validation) as one document of Wikipedia passages:
`glossator corpus create hotpot --name HotpotQA --lang en` and `glossator ingest hotpot hotpotqa:300`
(up to 2000). The rows are downloaded from the Hugging Face datasets-server and cached under
`GLOSSATOR_DATA_DIR` (default `data/`, git-ignored); if the download fails, save the JSONL at the
path the error message shows.

To write evaluation questions for a legal corpus, let the LLM draft candidates and review
each one by hand (the draft is a starting point, not ground truth):
`glossator eval draft gdpr --n 30 --seed 0 --out draft.jsonl`. Each JSONL line is an item with
`id`, `corpus_id`, `question`, `reference_answer`, `gold_section_keys` (e.g. `["art-6"]`;
a gold key also matches its paragraphs and points) and `tags`. About half the drafts need
two articles linked by a cross-reference.

Cross-reference extraction and chunk headings ("Considerando", "paragrafo") currently
support Italian EUR-Lex texts only, so use `--lang it`. Ask questions in the corpus
language: BM25 uses the corpus language's stemmer.

After any interruption (a crash or Ctrl-C), run `glossator ingest --recover-only` before
starting new ingests: it finishes the workflows left pending and exits non-zero if any of
them failed.

