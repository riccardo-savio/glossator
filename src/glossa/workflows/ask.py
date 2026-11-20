"""Durable ``ask``: retrieve → generate, one checkpointed DBOS step each.

The ``agentic`` strategy branches to ``run_agentic`` (a tool-calling loop, see
``glossa.workflows.agentic``) right after the corpus step; the other strategies follow the
path below.

``retrieve_step`` returns the retrieved chunks (at most ``top_k``): they are the run's
trace, inspectable in the workflow's step outputs. Timings are measured inside the steps,
so the workflow body stays deterministic and branches only on step outputs.
"""

import time

from dbos import DBOS

from glossa.answer import (
    NO_CONTEXT_ANSWER,
    AnswerFormat,
    AskResult,
    RawAnswer,
    build_messages,
    validate_citations,
)
from glossa.domain import Corpus, ScoredChunk
from glossa.inference.base import Usage
from glossa.inference.factory import get_chat_model, get_embedder, get_reranker
from glossa.inference.rerank import rerank_chunks
from glossa.store.repository import get_corpus
from glossa.strategies.base import AskRequest, get_strategy
from glossa.workflows.agentic import run_agentic
from glossa.workflows.runtime import current_settings, open_connection

__all__ = ["AskResult", "ask_wf"]


@DBOS.step()
def corpus_step(corpus_id: str) -> Corpus:
    """Load the corpus; ``NotFoundError`` if it does not exist (steps are not retried)."""
    with open_connection() as conn:
        return get_corpus(conn, corpus_id)


@DBOS.step()
def retrieve_step(req: AskRequest) -> tuple[list[ScoredChunk], Usage, float]:
    """Run the request's strategy; return (chunks in rank order, usage, latency in ms)."""
    settings = current_settings()
    start = time.perf_counter()
    with open_connection() as conn:
        corpus = get_corpus(conn, req.corpus_id)
        chunks, usage = get_strategy(req.strategy).retrieve(
            conn, req, corpus, get_embedder(settings)
        )
    return chunks, usage, (time.perf_counter() - start) * 1000


@DBOS.step()
def rerank_step(
    question: str, chunks: list[ScoredChunk], k: int
) -> tuple[list[ScoredChunk], float]:
    """Rerank the candidates with the cross-encoder; return (top-k reordered, latency in ms)."""
    reranker = get_reranker(current_settings())
    start = time.perf_counter()
    ranked = rerank_chunks(reranker, question, chunks, k)
    return ranked, (time.perf_counter() - start) * 1000


@DBOS.step()
def generate_step(
    question: str, chunks: list[ScoredChunk], answer_format: AnswerFormat
) -> tuple[RawAnswer, Usage, float]:
    """Ask the chat model for a cited answer; return (raw answer, usage, latency in ms)."""
    chat = get_chat_model(current_settings())
    start = time.perf_counter()
    raw, usage = chat.complete_json(
        build_messages(question, chunks, answer_format=answer_format), RawAnswer
    )
    return raw, usage, (time.perf_counter() - start) * 1000


@DBOS.workflow()
def ask_wf(req: AskRequest) -> AskResult:
    run_id = DBOS.workflow_id or ""
    corpus = corpus_step(req.corpus_id)
    if req.strategy == "agentic":
        return run_agentic(req, corpus, run_id)
    chunks, usage, retrieve_ms = retrieve_step(req)
    timings = {"retrieve": retrieve_ms}
    if req.strategy == "hybrid+rerank" and chunks:
        chunks, rerank_ms = rerank_step(req.question, chunks, req.top_k)
        timings["rerank"] = rerank_ms
    retrieved = [(str(sc.chunk.id), sc.score) for sc in chunks]
    if not chunks:
        return AskResult(
            run_id=run_id,
            answer=NO_CONTEXT_ANSWER[corpus.language],
            citations=[],
            dropped_citations=[],
            retrieved=retrieved,
            usage=usage,
            timings_ms=timings,
        )
    raw, gen_usage, generate_ms = generate_step(req.question, chunks, req.answer_format)
    citations, dropped = validate_citations(raw, chunks)
    return AskResult(
        run_id=run_id,
        answer=raw.answer,
        citations=citations,
        dropped_citations=dropped,
        retrieved=retrieved,
        usage=usage + gen_usage,
        timings_ms={**timings, "generate": generate_ms},
    )
