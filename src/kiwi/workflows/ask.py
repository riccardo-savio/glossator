"""Durable ``ask``: retrieve → generate, one checkpointed DBOS step each.

``retrieve_step`` returns the retrieved chunks (at most ``top_k``): they are the run's
trace, inspectable in the workflow's step outputs. Timings are measured inside the steps,
so the workflow body stays deterministic and branches only on step outputs.
"""

import time
from dataclasses import dataclass

import psycopg
from dbos import DBOS

from kiwi.answer import (
    NO_CONTEXT_ANSWER,
    Citation,
    RawAnswer,
    build_messages,
    validate_citations,
)
from kiwi.db.connection import connect
from kiwi.domain import Corpus, ScoredChunk
from kiwi.inference.base import Usage
from kiwi.inference.factory import get_chat_model, get_embedder
from kiwi.store.repository import get_corpus
from kiwi.strategies.base import AskRequest, get_strategy
from kiwi.workflows.runtime import current_settings


@dataclass(frozen=True)
class AskResult:
    run_id: str
    answer: str
    citations: list[Citation]
    dropped_citations: list[str]
    retrieved: list[tuple[str, float]]
    usage: Usage
    timings_ms: dict[str, float]


def _connect() -> psycopg.Connection:
    conn = connect(current_settings())
    conn.autocommit = True
    return conn


@DBOS.step()
def corpus_step(corpus_id: str) -> Corpus:
    """Load the corpus; ``NotFoundError`` if it does not exist (steps are not retried)."""
    with _connect() as conn:
        return get_corpus(conn, corpus_id)


@DBOS.step()
def retrieve_step(req: AskRequest) -> tuple[list[ScoredChunk], Usage, float]:
    """Run the request's strategy; return (chunks in rank order, usage, latency in ms)."""
    settings = current_settings()
    start = time.perf_counter()
    with _connect() as conn:
        corpus = get_corpus(conn, req.corpus_id)
        chunks, usage = get_strategy(req.strategy).retrieve(
            conn, req, corpus, get_embedder(settings)
        )
    return chunks, usage, (time.perf_counter() - start) * 1000


@DBOS.step()
def generate_step(question: str, chunks: list[ScoredChunk]) -> tuple[RawAnswer, Usage, float]:
    """Ask the chat model for a cited answer; return (raw answer, usage, latency in ms)."""
    chat = get_chat_model(current_settings())
    start = time.perf_counter()
    raw, usage = chat.complete_json(build_messages(question, chunks), RawAnswer)
    return raw, usage, (time.perf_counter() - start) * 1000


@DBOS.workflow()
def ask_wf(req: AskRequest) -> AskResult:
    run_id = DBOS.workflow_id or ""
    corpus = corpus_step(req.corpus_id)
    chunks, usage, retrieve_ms = retrieve_step(req)
    retrieved = [(str(sc.chunk.id), sc.score) for sc in chunks]
    if not chunks:
        return AskResult(
            run_id=run_id,
            answer=NO_CONTEXT_ANSWER[corpus.language],
            citations=[],
            dropped_citations=[],
            retrieved=retrieved,
            usage=usage,
            timings_ms={"retrieve": retrieve_ms},
        )
    raw, gen_usage, generate_ms = generate_step(req.question, chunks)
    citations, dropped = validate_citations(raw, chunks)
    return AskResult(
        run_id=run_id,
        answer=raw.answer,
        citations=citations,
        dropped_citations=dropped,
        retrieved=retrieved,
        usage=usage + gen_usage,
        timings_ms={"retrieve": retrieve_ms, "generate": generate_ms},
    )
