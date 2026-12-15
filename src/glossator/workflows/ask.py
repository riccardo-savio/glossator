"""Durable ``ask``: retrieve → generate, one checkpointed DBOS step each.

The ``agentic`` strategy branches to ``run_agentic`` (a tool-calling loop, see
``glossator.workflows.agentic``) right after the corpus step. ``auto`` runs the hybrid search,
then ``route_signals_step`` and ``route_step`` decide between answering from the results (the
hybrid path) and ``run_agentic`` seeded with them. ``long-context`` skips retrieval:
``context_step`` lists every chunk of the corpus (references only, no text) and
``long_answer_step`` sends them all in one call. The other strategies follow the path below.

``retrieve_step`` returns the retrieved chunks (at most ``top_k``): they are the run's
trace, inspectable in the workflow's step outputs. Timings are measured inside the steps,
so the workflow body stays deterministic and branches only on step outputs.
"""

import dataclasses
import time
import uuid

from dbos import DBOS
from pydantic import BaseModel

from glossator.answer import (
    NO_CONTEXT_ANSWER,
    AnswerFormat,
    AskResult,
    RawAnswer,
    build_long_context_messages,
    build_messages,
    estimate_tokens,
    validate_citations,
)
from glossator.domain import Chunk, Corpus, Language, ScoredChunk
from glossator.errors import ConfigError, InferenceError, LLMOutputError
from glossator.inference.base import Usage
from glossator.inference.factory import (
    get_chat_model,
    get_embedder,
    get_reranker,
    get_router,
    router_label,
)
from glossator.inference.rerank import rerank_chunks
from glossator.routing import EXCERPT_CHARS, MAX_UNCOVERED, ROUTE_FALLBACK, RouteInfo, RouteSignals
from glossator.store.repository import corpus_chunks_in_order, get_corpus
from glossator.store.sections import uncovered_references
from glossator.strategies.base import AskRequest, get_strategy
from glossator.workflows.agentic import run_agentic
from glossator.workflows.runtime import current_settings, open_connection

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


@DBOS.step()
def route_signals_step(chunks: list[ScoredChunk]) -> RouteSignals:
    """Headings of the results and the references they make that the results do not cover."""
    with open_connection() as conn:
        uncovered = uncovered_references(conn, [str(sc.chunk.id) for sc in chunks], MAX_UNCOVERED)
    return RouteSignals(
        headings=[sc.chunk.heading for sc in chunks],
        excerpts=[" ".join(sc.chunk.text.split())[:EXCERPT_CHARS] for sc in chunks],
        uncovered=uncovered,
    )


@DBOS.step()
def route_step(question: str, signals: RouteSignals, language: Language) -> RouteInfo:
    """Ask the router; a failing or unusable router routes to the agent, saying why."""
    start = time.perf_counter()
    settings = current_settings()
    try:
        info = get_router(settings).decide(question, signals, language)
    except InferenceError as exc:
        info = RouteInfo(
            route=ROUTE_FALLBACK, reason=f"router unavailable: {type(exc).__name__}: {exc}"
        )
    except LLMOutputError as exc:
        usage = exc.usage if isinstance(exc.usage, Usage) else Usage()
        info = RouteInfo(route=ROUTE_FALLBACK, reason=f"router output unusable: {exc}", usage=usage)
    return info.model_copy(
        update={
            "latency_ms": (time.perf_counter() - start) * 1000,
            "router": router_label(settings),
        }
    )


class ContextRef(BaseModel):
    """A chunk of the long-context prompt, without its text (checkpoints stay small)."""

    chunk_id: str
    section_id: str
    heading: str


@DBOS.step()
def context_step(req: AskRequest) -> tuple[list[ContextRef], int, float]:
    """The corpus's chunks in reading order, as references, and the estimated prompt tokens.

    ``ConfigError`` when the estimate exceeds ``LONG_CONTEXT_MAX_TOKENS``: the corpus is never
    cut to fit.
    """
    settings = current_settings()
    start = time.perf_counter()
    with open_connection() as conn:
        chunks = corpus_chunks_in_order(conn, req.corpus_id, req.profile)
    estimate = (
        estimate_tokens(build_long_context_messages(req.question, chunks, req.answer_format))
        if chunks
        else 0
    )
    if estimate > settings.long_context_max_tokens:
        raise ConfigError(
            f"corpus {req.corpus_id!r} (profile {req.profile}) takes about {estimate} tokens, "
            f"over LONG_CONTEXT_MAX_TOKENS={settings.long_context_max_tokens}"
        )
    refs = [
        ContextRef(chunk_id=str(c.id), section_id=str(c.section_id), heading=c.heading)
        for c in chunks
    ]
    return refs, estimate, (time.perf_counter() - start) * 1000


@DBOS.step()
def long_answer_step(req: AskRequest) -> tuple[RawAnswer, Usage, float]:
    """Ask the chat model with the whole corpus in context; (raw answer, usage, latency ms)."""
    chat = get_chat_model(current_settings())
    with open_connection() as conn:
        chunks = corpus_chunks_in_order(conn, req.corpus_id, req.profile)
    start = time.perf_counter()
    raw, usage = chat.complete_json(
        build_long_context_messages(req.question, chunks, req.answer_format), RawAnswer
    )
    return raw, usage, (time.perf_counter() - start) * 1000


def _long_context(req: AskRequest, corpus: Corpus, run_id: str) -> AskResult:
    refs, _, context_ms = context_step(req)
    timings = {"context": context_ms}
    retrieved = [(r.chunk_id, 0.0) for r in refs]
    if not refs:
        return AskResult(
            run_id=run_id,
            answer=NO_CONTEXT_ANSWER[corpus.language],
            citations=[],
            dropped_citations=[],
            retrieved=retrieved,
            usage=Usage(),
            timings_ms=timings,
        )
    raw, usage, generate_ms = long_answer_step(req)
    # validate_citations needs ids, headings and section ids only: textless stand-ins.
    stand_ins = [
        ScoredChunk(
            chunk=Chunk(
                id=uuid.UUID(r.chunk_id),
                section_id=uuid.UUID(r.section_id),
                document_id=uuid.UUID(int=0),
                corpus_id=req.corpus_id,
                profile=req.profile,
                ordinal=0,
                heading=r.heading,
                text="",
            ),
            score=0.0,
        )
        for r in refs
    ]
    citations, dropped = validate_citations(raw, stand_ins)
    return AskResult(
        run_id=run_id,
        answer=raw.answer,
        citations=citations,
        dropped_citations=dropped,
        retrieved=retrieved,
        usage=usage,
        timings_ms={**timings, "generate": generate_ms},
    )


def _answer(
    req: AskRequest,
    corpus: Corpus,
    run_id: str,
    chunks: list[ScoredChunk],
    usage: Usage,
    timings: dict[str, float],
    route: RouteInfo | None = None,
) -> AskResult:
    """Generate the cited answer from ``chunks`` (or say nothing was found)."""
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
            route=route,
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
        route=route,
    )


def _auto(req: AskRequest, corpus: Corpus, run_id: str) -> AskResult:
    chunks, usage, retrieve_ms = retrieve_step(req)
    timings = {"retrieve": retrieve_ms}
    if not chunks:
        route = RouteInfo(route="agent", reason="no results")
        seed: list[ScoredChunk] = []
    else:
        signals = route_signals_step(chunks)
        route = route_step(req.question, signals, corpus.language)
        usage += route.usage
        timings["route"] = route.latency_ms
        if route.route == "answer":
            return _answer(req, corpus, run_id, chunks, usage, timings, route)
        seed = chunks
    result = run_agentic(req, corpus, run_id, seed=seed)
    return dataclasses.replace(
        result,
        usage=usage + result.usage,
        timings_ms={**timings, **result.timings_ms},
        route=route,
    )


@DBOS.workflow()
def ask_wf(req: AskRequest) -> AskResult:
    run_id = DBOS.workflow_id or ""
    corpus = corpus_step(req.corpus_id)
    if req.strategy == "agentic":
        return run_agentic(req, corpus, run_id)
    if req.strategy == "auto":
        return _auto(req, corpus, run_id)
    if req.strategy == "long-context":
        return _long_context(req, corpus, run_id)
    chunks, usage, retrieve_ms = retrieve_step(req)
    timings = {"retrieve": retrieve_ms}
    if req.strategy == "hybrid+rerank" and chunks:
        chunks, rerank_ms = rerank_step(req.question, chunks, req.top_k)
        timings["rerank"] = rerank_ms
    return _answer(req, corpus, run_id, chunks, usage, timings)
