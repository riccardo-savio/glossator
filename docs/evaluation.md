# Evaluation

Back to the [README](../README.md). Results: [results.md](results.md).

`glossator eval run DATASET` asks every question of a dataset with each strategy and index
profile, and scores each answer. `DATASET` is `hotpotqa:<n>` (a benchmark: needs `--corpus`,
the corpus the same `hotpotqa:<n>` was ingested into) or `file:<path>` (a JSONL of reviewed
items, see `glossator eval draft`; `--corpus` keeps only that corpus's items).

```bash
uv run glossator eval run file:eval/datasets/eu-law-it.jsonl --strategy hybrid \
  --strategy agentic --profile plain --profile contextual --name eu-law-1
```

- `--strategy` (repeatable) defaults to every strategy but `long-context` (which sends the
  whole corpus on every question and runs only when named), `--profile` (repeatable) to
  `plain`; `--top-k`, `--max-steps` and `--max-tokens` apply to every run. `--skip N` leaves
  out the first N questions (with `hotpotqa:200 --skip 100`, questions 101 to 200: a slice
  for tuning that does not overlap an eval of `hotpotqa:100`).
- Before anything runs, the dataset is checked against the corpora (gold sections exist,
  each corpus has chunks for each profile) and every ask it implies is validated.
- Each question × strategy × profile is an ordinary `ask` run (see `glossator runs`), with the
  id `<eval>:<question>:<strategy>:<profile>`, started on the `eval` queue:
  `EVAL_CONCURRENCY` runs at a time (default 2) and at most `EVAL_RATE_LIMIT` runs started
  per minute (default: no limit).
- Each run gets one row of scores: retrieval recall of the gold sections, citation counts,
  tokens, model calls, latency and DBOS overhead; for a benchmark, exact match and F1 of a
  short answer; for a reviewed set, correctness and faithfulness from an LLM judge
  (`EVAL_JUDGE_MODEL`, whose tokens are not counted in the run's cost). A failed run is
  recorded with its error and the eval goes on; a run whose judge call fails keeps its other
  scores and is counted as `unjudged` in the final line.

The eval itself is a durable workflow: after a crash, `glossator runs recover` resumes it, and
completed runs and model calls are not repeated. `--name` defaults to the dataset name plus
a timestamp; running the same `--name` again reports the finished eval instead of rerunning
it (a different configuration or different questions under the same name is an error).
Failed runs are recorded permanently under that name: running it again returns the same
failures, so use a new `--name` to retry. An unfinished eval started by another glossator
version cannot be resumed (use a new `--name`).

While `glossator eval run` is running (it can take hours), do not run any other command that
launches DBOS (`ask`, `ingest`, `mcp`, `serve`, `runs recover`) against the same database:
it would take over the eval's in-flight runs and repeat model calls.

Prepare the corpora first, with the profiles you want to compare (`contextual` costs one
model call per passage or chunk, so use a smaller `n` for HotpotQA):

```bash
glossator corpus create hotpot --name HotpotQA --lang en
glossator ingest hotpot hotpotqa:300 --profile plain
glossator ingest hotpot hotpotqa:300 --profile contextual
glossator ingest gdpr <source> --profile contextual     # likewise for aiact
glossator eval run hotpotqa:300 --corpus hotpot --profile plain --profile contextual
```

For HotpotQA the asks use `answer_format="short"`, so exact match and F1 against the
reference answer are meaningful. `EVAL_RATE_LIMIT` caps how many asks start per minute, to
stay under a provider's rate limit. A changed `EVAL_CONCURRENCY` or `EVAL_RATE_LIMIT` takes
about one second to apply after launch.

## Reports

```bash
glossator eval list                                   # created, id, dataset, rows
glossator eval report [EVAL_ID]... [--price-in USD --price-out USD] [--out report.md]
```

Without ids, the latest eval is reported; several ids are merged into one table. The first
table has one row per dataset x strategy x profile (`n` runs, `err` failed ones):

- `recall`: share of gold sections found in the retrieved context; `EM` / `F1`: exact match
  and token F1 (benchmark); `correct` / `faithful`: LLM-judge verdicts (reviewed set);
  runs whose judge call failed are left out of those averages.
- `cit. valid`: citations kept over citations kept plus dropped.
- `tok in`, `tok out`, `LLM calls`, `steps`: mean per question; `p50 latency (s)`: median
  of the summed latencies of the run's timed steps (retrieval, rerank, model calls); the
  durable runtime's overhead is not included.
- `p50 DBOS overhead (ms)`: median time the durable runtime adds, defined as the span of the
  run's steps minus the latencies measured inside those steps. The untimed steps
  (`corpus_step`, `capabilities_step`) therefore fall into the overhead, and so does any
  downtime of a resumed run.
- `recall` is not comparable across strategies at face value: for `agentic` it is computed
  over all chunks the agent saw, for the simple strategies over the `--top-k` retrieved
  ones. Read it together with the tokens and the chunks seen. For `long-context` recall is
  1.0 by construction and the chunks seen are the whole corpus: every gold section is in the
  context.
- `--price-in` / `--price-out` (USD per million tokens, given together) add a `USD/q` column.
  The ingestion `USD` column prices embedding tokens with `--price-in` too (the chat input
  price), so it is only a rough figure unless the embedding model costs the same.

`auto` rows name the router that decided them, e.g. `auto (systemone wald-4b 0.5)`, so evals
of the same dataset with different routers stay apart (runs from before the router was
recorded show plain `auto`). When the report holds `auto` runs, a router table follows, one
row per dataset × router × profile:

- `agent share`: share of questions routed to the agent (and `agent share by tag`, per tag
  of the dataset, e.g. `single` / `reference` in the reviewed set);
- `right (answer)` / `right (agent)`: share of right answers on each route, where right is
  the judge's `correct` on a reviewed set and F1 ≥ 0.5 on a benchmark;
- `missed`: routed to `answer`, not right, while `agentic` was right on the same question;
  `wasted`: routed to `agent` while `hybrid` was already right. Runs are paired by dataset,
  question and profile across all the reported evals, so an eval of `auto` alone can be
  reported together with an earlier eval of `hybrid` and `agentic`;
- `router tok in`: mean router input tokens per question (already included in `tok in`);
  `model tok in`: the rest of `tok in`, the tokens of the chat model that answers and runs
  the agent. The two are apart because the routers may run on different hardware: the
  `systemone` classifier can run on CPU, while the chat model usually takes a GPU.

The last table is the ingestion cost per corpus and profile: embedding tokens, and for
`contextual` the tokens and calls spent writing chunk contexts (plus `USD` with prices).
Judge and drafting tokens are not part of any run's cost.

