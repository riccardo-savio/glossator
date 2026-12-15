# Retrieval strategies

Back to the [README](../README.md). Results: [results.md](results.md).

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
setting: in the [evaluation](results.md) it is as right as `chat` or more on three of the four
dataset and profile pairs (all but eu-law `contextual`, 0.92 against 0.94), misses fewer
questions that needed the agent, and since the classifier runs on CPU the GPU that serves
the chat model gets 48–85% of the input tokens of `agentic`, against 71–90% with `chat`.
The threshold was chosen on the evaluation's own questions (see [Results](results.md)). Counting the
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


## Long context

`--strategy long-context` skips retrieval: the whole corpus, every chunk of the requested
profile in reading order (recitals, articles with their paragraphs and points, annexes), goes
to the chat model in one call, followed by the question. It is the baseline for the "just use
a long context window" argument, and the costly end of the comparison: the AI Act is about
175,000 prompt tokens per question, the GDPR about 105,000, the HotpotQA passages about 171,000
(as counted by Qwen 3.8).

- The prompt puts the corpus first and the question last, unlike the other strategies (question
  first). Every question on a corpus then shares the same prefix, which a server with prefix
  caching computes once.
- Citations are verified exactly as in the other strategies: chunk ids, or section ids standing
  for their chunks.
- The run has three steps: `corpus_step`, `context_step` (the chunk references and an estimated
  token count; the text is not checkpointed, so a run stays small) and `long_answer_step` (the
  model call).
- A corpus whose prompt is estimated above `LONG_CONTEXT_MAX_TOKENS` (default 400,000) is refused
  with an error before any model call; it is never cut to fit. The estimate uses `tiktoken`
  (`o200k_base`), so it differs from the server's count: on Qwen 3.8 it was 3–4% high on the two
  Italian acts and 10% low on the English HotpotQA passages. Leave a margin; the run's usage
  reports the real count.
- `glossator eval run` evaluates it only when named with `--strategy long-context`.

```bash
uv run glossator ask aiact "Quali obblighi ha il fornitore di un sistema ad alto rischio?" \
  --strategy long-context
```
