# Results

Back to the [README](../README.md). How the numbers are produced: [evaluation.md](evaluation.md).

## Round 2: on-premises Qwen and the `auto` strategy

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

## Round 1: `gpt-5-mini`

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

