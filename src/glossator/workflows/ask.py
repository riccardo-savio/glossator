"""Durable ``ask``: retrieve → generate, one checkpointed DBOS step each.

The ``agentic`` strategy branches to ``run_agentic`` (a tool-calling loop, see
``glossator.workflows.agentic``) right after the corpus step. ``auto`` runs the hybrid search,
then ``route_signals_step`` and ``route_step`` decide between answering from the results (the
hybrid path) and ``run_agentic`` seeded with them. The other strategies follow the path below.

``retrieve_step`` returns the retrieved chunks (at most ``top_k``): they are the run's
trace, inspectable in the workflow's step outputs. Timings are measured inside the steps,
so the workflow body stays deterministic and branches only on step outputs.
"""

import dataclasses
import time

from dbos import DBOS

from glossator.answer import (
    NO_CONTEXT_ANSWER,
    AnswerFormat,
    AskResult,
    RawAnswer,
    build_messages,
    validate_citations,
)
from glossator.domain import Corpus, Language, ScoredChunk
from glossator.errors import InferenceError, LLMOutputError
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
from glossator.store.repository import get_corpus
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
    chunks, usage, retrieve_ms = retrieve_step(req)
    timings = {"retrieve": retrieve_ms}
    if req.strategy == "hybrid+rerank" and chunks:
        chunks, rerank_ms = rerank_step(req.question, chunks, req.top_k)
        timings["rerank"] = rerank_ms
    return _answer(req, corpus, run_id, chunks, usage, timings)
