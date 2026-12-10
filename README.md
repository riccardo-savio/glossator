# glossator

glossator is a durable agentic RAG engine built on [DBOS](https://docs.dbos.dev) and a single
[ParadeDB](https://www.paradedb.com) Postgres instance. Ingestion and question answering run
as resumable workflows: if the process dies mid-run, the next start picks up from the last
completed step instead of redoing (and re-paying for) the work. Hybrid retrieval (dense
vectors + BM25, fused with RRF) and citations verified against the retrieved context come
from the same database. The first corpora are EU legal acts (GDPR, AI Act).

Status: work in progress. Plans 1 (foundations), 2 (agentic retrieval, run inspection), 3
(contextual retrieval, reranking, evaluation, tracing) and 4 (the `auto` strategy) are
implemented and evaluated (see Results and the Roadmap).

## Quickstart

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

`glossator ask` uses the `auto` strategy unless told otherwise (see Auto strategy): it prints
the route it took and why, then the answer, the numbered citations with their headings, any citations
dropped because they did not point at retrieved context, and one line with tokens, model
calls and latencies. `--json` prints the full result as JSON and nothing else.
Options: `--strategy auto|hybrid|hybrid+rerank|dense|agentic` (default `auto`), `--top-k N`, `--max-steps N`, `--max-tokens N`.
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

## Agentic retrieval

`--strategy agentic` replaces the fixed retrieve-then-generate pipeline with a tool-calling
loop: the model decides what to look at, and every model turn and tool call is a
checkpointed step of the run. It has four tools:

- `search` finds chunks by hybrid, dense or BM25 search;
- `read_section` reads a whole section of an act;
- `follow_reference` jumps to the sections a passage cross-references;
- `answer` ends the run with a text and the chunk ids it cites. Citations are verified
  against what the agent actually retrieved, like in the other strategies.

`--max-steps` (default 8) caps the model turns and `--max-tokens` (default 100000) caps the
tokens the run may spend. When either budget runs out the agent is made to answer with what
it has, and the result says `note: budget exhausted, the answer may be incomplete`.

```bash
uv run glossator ask aiact "Un sistema di identificazione biometrica remota è ad alto rischio? \
Quali obblighi ha il fornitore?" --strategy agentic
```

A multi-hop question like this one is where the agent pays off: it searches for the
classification, follows the reference to the annex, then searches for the provider's
obligations. The agentic strategy needs a chat model with tool calling.

## Auto strategy

`auto`, the default of `glossator ask`, the MCP `ask` tool and `POST /ask`, spends the agent only
on the questions that need it. It runs the hybrid search, then a router looks at what the
search found and decides:

- `answer`: the results are enough, and the answer is generated from them as with `hybrid`;
- `agent`: they are not, and the agent starts from those results (they are shown to it and
  citable) to search and read what is missing.

The router sees the question, the heading and the opening text (300 characters) of each
result, and the **uncovered references**:
the provisions the results cite that the search did not bring (a reference to `art-66/par-2`
is covered by a result from that paragraph, from `art-66` as a whole, or from a section below
it; a result from `art-66/par-1` does not cover it). On a corpus without cross-references
(HotpotQA) it decides on the results alone. When the agent takes over, the results are shown
to it as short excerpts (500 characters) and it reads in full what it needs with
`read_section`. An empty search goes straight to the agent
(`no results`), and so does a router that fails or answers something unusable, with the
reason saying so: the router never makes an ask fail.

Two routers, chosen with `ROUTER_PROVIDER`:

- `chat` (default) asks a chat model for `{"route", "reason"}`, the reason being one sentence
  in the corpus language. `ROUTER_MODEL`, `ROUTER_BASE_URL` and `ROUTER_API_KEY` default to
  the `LLM_*` ones (the API key only while the URL does too: a router on another host never
  gets `LLM_API_KEY`); `ROUTER_EXTRA_BODY` adds server-specific options, for example
  `{"chat_template_kwargs": {"enable_thinking": false}}` to run a Qwen3 model without its
  thinking phase, which makes routing several times faster.
- `systemone` calls a System One classification endpoint (`<ROUTER_BASE_URL>/systemone`) with
  three typed questions (route, coverage of the question, whether it links several
  provisions) and routes to the agent when P(agent) ≥ `ROUTER_AGENT_THRESHOLD` (default 0.4).
  Its reason lists the three answers, e.g. `route: agent 0.82 · coverage 1.2/3 · linking 0.91`.

`chat` is the default because it works with any OpenAI-compatible endpoint. Where a System
One endpoint is available, `systemone` with the default threshold (0.4) is the recommended
setting: in the evaluation below it is as right as `chat` or more on three of the four
dataset and profile pairs (all but eu-law `contextual`, 0.92 against 0.94), misses fewer
questions that needed the agent, and since the classifier runs on CPU the GPU that serves
the chat model gets 48–85% of the input tokens of `agentic`, against 71–90% with `chat`.
The threshold was chosen on the evaluation's own questions (see Results). Counting the
classifier's own tokens too, `auto` with `systemone` reads more tokens than `agentic`: the
saving is in GPU time, not in tokens.

A router call has its own timeout, `ROUTER_TIMEOUT_S` (default 30 s), and no retries, since
a failure only sends the question to the agent; chat and embedding calls wait up to
`LLM_TIMEOUT_S` (default 180 s) per attempt.

The decision is part of the run: `glossator ask` prints `route: agent — <reason>` before the
answer, `--json`, MCP and HTTP results carry a `route` object (`route`, `reason`, `p_agent`,
`usage`, `latency_ms`), and `glossator runs show` lists the `route_signals_step` and `route_step`
steps. The router's tokens and call count are part of the run's usage.

## Contextual retrieval

`glossator ingest <corpus> <source> --profile contextual` indexes each chunk together with a
short LLM-written context (1-2 sentences, in the corpus language) that situates it in its
document: the model sees the chunk plus the text of its top-level section (article, recital,
annex), capped at 2000 tokens. The context feeds both the BM25 field and the embedding.

The cost is one LLM call per chunk, run `CONTEXT_CONCURRENCY` at a time. Generation is
durable and resumable: each context is saved as soon as it arrives, and a restarted ingestion
only generates the missing ones. Token costs are printed by `ingest` and stored per profile.
Both profiles can coexist on the same documents; compare them on your own questions with
`glossator eval`. Ask against the contextual index with `glossator ask <corpus> "..." --profile
contextual` (or `profile` in the MCP `ask` tool); it combines with every strategy and needs
a corpus ingested with that profile.

## Reranking

`--strategy hybrid+rerank` retrieves the 30 best hybrid candidates (or `--top-k` if larger),
then a cross-encoder reranker re-scores them against the question and keeps the top `--top-k`
for the answer. Reranking is its own checkpointed step in the run (`rerank_step`), reported
as `rerank` in the timings; an empty retrieval skips it.

- **Local model (default, `RERANK_PROVIDER=local`).** Runs on your machine through
  `fastembed`; the model is downloaded on first use. The default,
  `jinaai/jina-reranker-v2-base-multilingual`, is licensed CC-BY-NC-4.0 (non-commercial): set
  `RERANK_MODEL` to another model supported by fastembed if that does not fit your use.
- **Remote endpoint (`RERANK_PROVIDER=remote`).** Any service exposing a `/rerank`-compatible
  API (Jina/Cohere style); set `RERANK_BASE_URL`, `RERANK_MODEL` and `RERANK_API_KEY`.

## Evaluation

`glossator eval run DATASET` asks every question of a dataset with each strategy and index
profile, and scores each answer. `DATASET` is `hotpotqa:<n>` (a benchmark: needs `--corpus`,
the corpus the same `hotpotqa:<n>` was ingested into) or `file:<path>` (a JSONL of reviewed
items, see `glossator eval draft`; `--corpus` keeps only that corpus's items).

```bash
uv run glossator eval run file:eval/datasets/eu-law-it.jsonl --strategy hybrid \
  --strategy agentic --profile plain --profile contextual --name eu-law-1
```

- `--strategy` (repeatable) defaults to all five strategies, `--profile` (repeatable) to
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

### Reports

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
  ones. Read it together with the tokens and the chunks seen.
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

## Results

### Round 2: on-premises Qwen and the `auto` strategy

Chat model and judge `qwen-3.8-27b` (on-premises, thinking off for the router), embeddings
`qwen3-embedding-0.6b`, local reranker `jina-reranker-v2-base-multilingual` on an Apple M3
Pro CPU, `--top-k 8`, `EVAL_CONCURRENCY=2`. The `contextual` indexes are the ones of round 1,
whose chunk contexts were written by `gpt-5-mini`. `auto` ran three times: with the `chat`
router (the same Qwen model) in the evals `eu-law-2` and `hotpot-2`, together with every
other strategy, and with the `systemone` router (`wald-4b`) at threshold 0.5 in
`eu-law-2-s1b` and `hotpot-2-s1b` and at 0.4 in `eu-law-2-s1c` and `hotpot-2-s1c`, `auto`
alone. The router prompt, the excerpt lengths and the agent's seed were tuned on HotpotQA
questions 101–200 only (a separate corpus, `hotpot-dev`); none of the questions below was
used for tuning. Three choices were made after these results, though: the
recommended router (on the tuning slice the planned rule, highest F1, picked `chat`: 0.82
against 0.78); the threshold, first left at 0.5 where the tuning slice had the fewest missed
plus wasted runs at 0.7 (on the runs below, 0.7 would send 3 of 50 eu-law questions and 9–10
of 100 HotpotQA ones to the agent, against 9–13 and 23 at 0.5); and then the default
threshold 0.4. That one was picked by replaying the stored P(agent) of the 0.5 runs at other
thresholds, pairing each question that would change route with its `hybrid` or `agentic`
run, and only then measured in the `s1c` evals: it is fitted to these questions, and eu-law
has no other reviewed questions to check it on. `glossator eval report eu-law-2 eu-law-2-s1b
eu-law-2-s1c` (and the same for `hotpot-2`) prints these tables, with `auto` split by router.

`eu-law-2` (the 50 reviewed questions, both profiles; 700 runs, 1 failed on an embedding
endpoint error, in `auto (wald 0.5)` plain):

| strategy | profile | recall | correct | faithful | cit. valid | tok in | tok out | LLM calls | p50 latency (s) | p50 DBOS overhead (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | plain | 0.90 | 0.68 | 0.92 | 1.00 | 1888 | 2231 | 2 | 10.5 | 67 |
| dense | contextual | 0.92 | 0.74 | 0.90 | 1.00 | 1859 | 1823 | 2 | 12.4 | 69 |
| hybrid | plain | 0.95 | 0.80 | 0.94 | 0.99 | 2024 | 1944 | 2 | 13.0 | 70 |
| hybrid | contextual | 0.93 | 0.74 | 0.96 | 1.00 | 1929 | 1714 | 2 | 11.7 | 70 |
| hybrid+rerank | plain | 0.96 | 0.78 | 0.94 | 1.00 | 1884 | 1500 | 2 | 23.0 | 98 |
| hybrid+rerank | contextual | 0.96 | 0.80 | 0.94 | 1.00 | 1843 | 1626 | 2 | 25.2 | 76 |
| agentic | plain | 1.00 | 0.98 | 0.82 | 1.00 | 10181 | 1290 | 5 | 13.8 | 258 |
| agentic | contextual | 1.00 | 0.98 | 0.84 | 1.00 | 10453 | 1370 | 5 | 12.7 | 282 |
| auto (chat) | plain | 1.00 | 0.90 | 0.78 | 0.97 | 8386 | 1575 | 4 | 13.6 | 335 |
| auto (chat) | contextual | 0.99 | 0.94 | 0.86 | 1.00 | 8185 | 1666 | 4 | 13.5 | 297 |
| auto (wald 0.5) | plain | 0.99 | 0.88 | 0.86 | 1.00 | 13150 | 2041 | 4 | 12.4 | 245 |
| auto (wald 0.5) | contextual | 0.98 | 0.86 | 0.88 | 1.00 | 15399 | 1823 | 4 | 15.8 | 242 |
| auto (wald 0.4) | plain | 1.00 | 0.96 | 0.94 | 1.00 | 14193 | 1326 | 4 | 12.9 | 251 |
| auto (wald 0.4) | contextual | 0.99 | 0.92 | 0.90 | 1.00 | 13054 | 1427 | 4 | 10.9 | 252 |

`hotpot-2` (the first 100 HotpotQA questions, both profiles; 1400 runs, 1 failed on an
embedding endpoint timeout, in `auto (chat)` contextual):

| strategy | profile | recall | EM | F1 | cit. valid | tok in | tok out | LLM calls | p50 latency (s) | p50 DBOS overhead (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | plain | 0.91 | 0.69 | 0.76 | 0.99 | 1566 | 707 | 2 | 3.9 | 59 |
| dense | contextual | 0.90 | 0.61 | 0.72 | 1.00 | 1542 | 874 | 2 | 3.8 | 61 |
| hybrid | plain | 0.91 | 0.67 | 0.74 | 1.00 | 1568 | 694 | 2 | 3.7 | 59 |
| hybrid | contextual | 0.90 | 0.61 | 0.72 | 1.00 | 1554 | 903 | 2 | 4.1 | 61 |
| hybrid+rerank | plain | 0.95 | 0.65 | 0.78 | 1.00 | 1526 | 683 | 2 | 12.9 | 76 |
| hybrid+rerank | contextual | 0.95 | 0.62 | 0.76 | 1.00 | 1553 | 544 | 2 | 13.1 | 66 |
| agentic | plain | 0.96 | 0.66 | 0.83 | 1.00 | 7499 | 656 | 5 | 4.6 | 185 |
| agentic | contextual | 0.94 | 0.67 | 0.84 | 0.99 | 6395 | 602 | 5 | 4.7 | 179 |
| auto (chat) | plain | 0.97 | 0.66 | 0.80 | 1.00 | 5311 | 758 | 4 | 4.4 | 245 |
| auto (chat) | contextual | 0.98 | 0.67 | 0.81 | 1.00 | 5772 | 896 | 4 | 4.8 | 250 |
| auto (wald 0.5) | plain | 0.97 | 0.70 | 0.83 | 1.00 | 8028 | 445 | 4 | 3.6 | 244 |
| auto (wald 0.5) | contextual | 0.96 | 0.66 | 0.80 | 1.00 | 7956 | 784 | 4 | 3.6 | 258 |
| auto (wald 0.4) | plain | 0.97 | 0.72 | 0.86 | 1.00 | 9156 | 800 | 4 | 3.6 | 240 |
| auto (wald 0.4) | contextual | 0.97 | 0.69 | 0.82 | 1.00 | 9781 | 669 | 4 | 3.5 | 249 |

`tok in` of `auto` includes the router's tokens. The router table splits them out; `GPU tok
in`, computed from the report's columns, is what lands on the GPU that serves the chat
model: all of `tok in` for the `chat` router, which is that same model, and `model tok in`
(everything but the router) for `wald`, which runs on CPU.
`missed` and `wasted` pair each `auto` run with the `hybrid` and `agentic` runs of the same
question and profile.

| dataset | router | profile | agent share | right (answer) | right (agent) | missed | wasted | router tok in | GPU tok in | GPU tok vs agentic | agent share by tag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| eu-law-it | chat | plain | 0.52 | 0.88 | 0.92 | 3 | 17 | 1452 | 8386 | 82% | reference 0.76, single 0.28 |
| eu-law-it | chat | contextual | 0.46 | 0.93 | 0.96 | 2 | 13 | 1449 | 8185 | 78% | reference 0.60, single 0.32 |
| eu-law-it | wald 0.5 | plain | 0.18 | 0.85 | 1.00 | 5 | 6 | 8098 | 5052 | 50% | reference 0.21, single 0.16 |
| eu-law-it | wald 0.5 | contextual | 0.26 | 0.84 | 0.92 | 6 | 6 | 8077 | 7322 | 70% | reference 0.36, single 0.16 |
| eu-law-it | wald 0.4 | plain | 0.34 | 0.97 | 0.94 | 1 | 8 | 8080 | 6113 | 60% | reference 0.48, single 0.20 |
| eu-law-it | wald 0.4 | contextual | 0.40 | 0.90 | 0.95 | 3 | 11 | 8077 | 4977 | 48% | reference 0.60, single 0.20 |
| hotpotqa:100 | chat | plain | 0.31 | 0.90 | 0.74 | 3 | 16 | 828 | 5311 | 71% | bridge 0.37, comparison 0.10 |
| hotpotqa:100 | chat | contextual | 0.34 | 0.89 | 0.79 | 3 | 18 | 827 | 5772 | 90% | bridge 0.41, comparison 0.10 |
| hotpotqa:100 | wald 0.5 | plain | 0.23 | 0.91 | 0.78 | 2 | 9 | 4339 | 3689 | 49% | bridge 0.29, comparison 0.00 |
| hotpotqa:100 | wald 0.5 | contextual | 0.23 | 0.87 | 0.83 | 5 | 9 | 4327 | 3629 | 57% | bridge 0.29, comparison 0.00 |
| hotpotqa:100 | wald 0.4 | plain | 0.28 | 0.93 | 0.86 | 1 | 13 | 4340 | 4816 | 64% | bridge 0.35, comparison 0.00 |
| hotpotqa:100 | wald 0.4 | contextual | 0.30 | 0.91 | 0.73 | 3 | 14 | 4329 | 5452 | 85% | bridge 0.38, comparison 0.00 |

- The success criterion set before the evaluation was: on eu-law, `correct` of `auto` within
  0.04 of `agentic` with at most half its input tokens; on HotpotQA, F1 within 0.04 of
  `agentic`. **HotpotQA meets it with every router** (F1 0.80–0.86 against 0.83–0.84;
  `wald 0.4` on `plain` beats `agentic`, 0.86). **eu-law does not, though `wald 0.4` misses
  it narrowly**: 0.96 `correct` on `plain`, within the limit, at 60% of `agentic`'s GPU
  tokens, and 0.92 on `contextual`, 0.02 short, at 48%. The `chat` router reaches 0.90–0.94
  at 78–82% of the tokens, because it sends half the questions to the agent and 30 of those
  100 runs were already right with `hybrid`; `wald 0.5` spends 50–70% of the GPU tokens but
  answers directly on questions that needed the agent (11 missed), `correct` 0.86–0.88.
- `wald` is the more selective router: at 0.5 a quarter of the questions go to the agent
  (a third to a half with `chat`) and it wastes half as many agent runs (30 against 64 over
  both datasets), but misses 18 questions that needed the agent (11 with `chat`). At 0.4 it
  sends 28–40%, misses 8 and wastes 46. At 0.5 it barely tells eu-law questions with a
  cross-reference from single-article ones (agent share 0.21 against 0.16 on `plain`); at
  0.4 the gap widens (0.48 against 0.20), still narrower than with `chat` (0.76 against 0.28).
- Starting the agent from the search results does not make it cheaper. On the questions sent
  to it, the agent branch of `auto` reads about as many tokens as `agentic` on the same
  questions with the `chat` router (−5% to +25%), and up to twice as many with `wald` at 0.5 on
  eu-law (18789 and 22766 against 12722 and 11756), which sends it fewer and likely harder
  questions. The results ride along in every turn, and on eu-law the 500-character excerpts cut
  the longer articles, which the agent then reads again. The saving of `auto` comes only from
  the questions it answers directly.
- 99–100% of the `agentic` citations are now valid (0.91–0.99 in round 1): a section id the
  agent cites now resolves to the chunks of that section it read. `auto (chat)` on `plain`
  eu-law keeps 0.97: 4 dropped citations, ids the run never saw, dropped as they should be.
- Qwen answers HotpotQA a little better than `gpt-5-mini` did (`hybrid` F1 0.72–0.74 against
  0.69–0.72, `agentic` 0.83–0.84 against 0.81–0.82) and is faster (p50 3.6–4.8 s against
  7–13 s, reranker aside); on eu-law `agentic` stays at 0.98 `correct`. The judge changed
  with the model, so the `correct` and `faithful` of the two rounds are not directly
  comparable.
- `auto`'s DBOS overhead (242–335 ms) is above that of `agentic` (179–282 ms): two more
  checkpointed steps (`route_signals_step`, `route_step`) on every run, and the agent's turns
  on the agent route: about 2% of the latency on eu-law, 6–7% on HotpotQA.

### Round 1: `gpt-5-mini`

`eu-law-1`: the 50 reviewed questions of `eval/datasets/eu-law-it.jsonl` (25 GDPR, 25 AI
Act, half of them needing two articles linked by a cross-reference), every strategy on both
index profiles, `--top-k 8`. Chat model and judge `gpt-5-mini`, embeddings
`qwen3-embedding-0.6b`, local reranker `jina-reranker-v2-base-multilingual` on an Apple M3
Pro CPU, `EVAL_CONCURRENCY=2`. 400 runs, none failed.

| strategy | profile | recall | correct | faithful | cit. valid | tok in | tok out | LLM calls | p50 latency (s) | p50 DBOS overhead (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | plain | 0.88 | 0.72 | 0.90 | 1.00 | 1952 | 1096 | 2 | 12.1 | 82 |
| dense | contextual | 0.92 | 0.82 | 1.00 | 0.99 | 1928 | 1083 | 2 | 13.7 | 74 |
| hybrid | plain | 0.96 | 0.80 | 1.00 | 0.99 | 2159 | 1027 | 2 | 13.0 | 76 |
| hybrid | contextual | 0.93 | 0.84 | 0.98 | 1.00 | 2041 | 1025 | 2 | 12.8 | 77 |
| hybrid+rerank | plain | 0.96 | 0.82 | 0.98 | 1.00 | 1981 | 1021 | 2 | 23.9 | 100 |
| hybrid+rerank | contextual | 0.96 | 0.82 | 0.94 | 0.99 | 1895 | 997 | 2 | 26.4 | 86 |
| agentic | plain | 0.96 | 0.96 | 0.94 | 0.91 | 8557 | 1641 | 5 | 19.1 | 278 |
| agentic | contextual | 0.98 | 0.98 | 0.94 | 0.97 | 7733 | 1598 | 5 | 18.9 | 260 |

Index cost of the `contextual` profile (one context call per chunk):

| corpus | chunks | embedding tokens (plain → contextual) | context tokens in | context tokens out |
|---|---|---|---|---|
| gdpr | 582 | 111214 → 170969 | 532113 | 235484 |
| aiact | 789 | 190337 → 283112 | 997735 | 352180 |

- With 50 questions one question is 0.02, so differences of a few hundredths are noise.
- `agentic` answers the most questions correctly (0.96–0.98 against 0.72–0.84), at about
  four times the input tokens, five model calls and a few more seconds per question; its
  citations are slightly less often valid.
- `contextual` mostly helps `dense` (recall 0.88 → 0.92, correct 0.72 → 0.82); with BM25 in
  the mix (`hybrid`) the gain in correctness is small and recall does not improve.
- The reranker does not improve recall over `hybrid` here and doubles the latency on CPU.
- DBOS checkpointing costs 74–100 ms per run for the fixed pipelines and about 270 ms for
  `agentic`, which checkpoints every model turn and tool call: under 2% of the latency.
- The judge is the same model that answers, so absolute correctness is optimistic; the
  comparison between configurations is the meaningful part.

`hotpot-1`: the first 100 questions of HotpotQA (distractor, validation), whose 996
Wikipedia passages are one corpus, every strategy on both profiles, short answers scored by
exact match and F1. Same models and settings as above. 800 runs; 6 failed on endpoint
timeouts (two questions), counted in `err` and left out of the averages.

| strategy | profile | err | recall | EM | F1 | cit. valid | tok in | tok out | LLM calls | p50 latency (s) | p50 DBOS overhead (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | plain | 1 | 0.91 | 0.60 | 0.70 | 0.98 | 1449 | 545 | 2 | 7.5 | 69 |
| dense | contextual | 1 | 0.90 | 0.60 | 0.72 | 1.00 | 1423 | 541 | 2 | 8.0 | 66 |
| hybrid | plain | 0 | 0.90 | 0.63 | 0.72 | 1.00 | 1446 | 543 | 2 | 8.1 | 67 |
| hybrid | contextual | 0 | 0.90 | 0.55 | 0.69 | 1.00 | 1436 | 527 | 2 | 7.3 | 66 |
| hybrid+rerank | plain | 1 | 0.95 | 0.61 | 0.74 | 1.00 | 1403 | 512 | 2 | 16.2 | 92 |
| hybrid+rerank | contextual | 1 | 0.95 | 0.60 | 0.74 | 1.00 | 1425 | 509 | 2 | 17.0 | 85 |
| agentic | plain | 1 | 0.97 | 0.66 | 0.81 | 0.99 | 4149 | 860 | 4 | 12.3 | 221 |
| agentic | contextual | 1 | 0.96 | 0.66 | 0.82 | 0.99 | 4558 | 894 | 4 | 13.0 | 211 |

The `contextual` profile cost 996 context calls (390825 tokens in, 392775 out) and raised
the embedding tokens from 138499 to 198246.

- `agentic` is again the best (F1 0.81–0.82 against 0.69–0.74), at about three times the
  input tokens.
- On multi-hop Wikipedia questions the reranker earns its place: recall 0.90 → 0.95 over
  `hybrid`, F1 +0.02–0.05, at twice the latency on CPU.
- `contextual` does not help here: each passage is short and self-contained, so the added
  context brings little the passage did not already say.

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

For development, run `glossator serve` in one terminal and the Vite dev server in another. Vite
proxies `/ask`, `/runs`, `/corpora` and `/chunks` to `127.0.0.1:8000`:

```bash
cd web && npm ci && npm run dev    # http://localhost:5173/ui/
cd web && npm run lint && npm run typecheck && npm test   # checks
```

## Configuration

See `.env.example`; every variable is documented there.

- The chat model needs an OpenAI-compatible endpoint with tool calling and structured
  output. The embedding endpoint must return vectors of exactly `EMBED_DIM` dimensions.
  `EMBED_DIM` is fixed when the schema is created; a mismatch is an error, not a migration.
- API keys may be empty for local endpoints such as Ollama.
- Run one glossator process per database at a time. DBOS identifies the executor by a shared id,
  so a second concurrent process can re-run the first one's in-flight workflows.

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

## License

glossator's code is MIT licensed. The `paradedb/paradedb` image used for the database ships
`pg_search`, which is AGPL licensed; it runs as a separate service and is not part of glossator.
