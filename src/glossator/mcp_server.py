"""MCP server exposing ask, search and list_corpora over stdio."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field, TypeAdapter, ValidationError

from glossator.config import Settings
from glossator.errors import GlossatorError
from glossator.inference.factory import get_embedder
from glossator.retrieval import search_chunks
from glossator.store.repository import get_corpus
from glossator.store.repository import list_corpora as load_corpora
from glossator.strategies.base import AskRequest
from glossator.workflows.ask import AskResult, ask_wf
from glossator.workflows.runtime import open_connection

SEARCH_PROFILE = "plain"


@contextmanager
def _tool_errors() -> Iterator[None]:
    """Report expected failures to the client as readable tool errors; the server stays up."""
    try:
        yield
    except (GlossatorError, ValidationError) as exc:
        raise ToolError(str(exc)) from exc


def build_mcp(settings: Settings) -> FastMCP:
    mcp = FastMCP("glossator")

    @mcp.tool
    def list_corpora() -> list[dict[str, Any]]:
        """List the available corpora. Use the returned ids as corpus_id in the other tools."""
        with _tool_errors(), open_connection() as conn:
            return [
                {"id": c.id, "name": c.name, "language": c.language} for c in load_corpora(conn)
            ]

    @mcp.tool
    def search(
        corpus_id: str,
        query: str,
        mode: Literal["hybrid", "dense", "keyword"] = "hybrid",
        k: Annotated[int, Field(ge=1, le=50)] = 8,
    ) -> list[dict[str, Any]]:
        """Search a corpus and return the best matching chunks, without generating an answer.

        Use list_corpora to get valid corpus ids. Modes: hybrid (dense + keyword, default),
        dense (semantic only), keyword (BM25 only, good for exact terms and article numbers).
        """
        with _tool_errors():
            if not query.strip():
                raise ToolError("query must not be empty")
            with open_connection() as conn:
                corpus = get_corpus(conn, corpus_id)
                hits, _usage = search_chunks(
                    conn, corpus, SEARCH_PROFILE, query, mode, k, get_embedder(settings)
                )
            return [
                {
                    "chunk_id": str(h.chunk.id),
                    "section_id": str(h.chunk.section_id),
                    "heading": h.chunk.heading,
                    "text": h.chunk.text,
                    "score": h.score,
                }
                for h in hits
            ]

    @mcp.tool
    def ask(
        corpus_id: str,
        question: str,
        strategy: Literal[
            "auto", "hybrid", "hybrid+rerank", "dense", "agentic", "long-context"
        ] = "auto",
        max_steps: Annotated[int, Field(ge=1, le=30)] = 8,
        profile: Literal["plain", "contextual"] = "plain",
    ) -> dict[str, Any]:
        """Answer a question from a corpus, with citations verified against the sources.

        Use list_corpora to get valid corpus ids. Strategy auto (default) runs a hybrid search,
        then a router decides whether the results are enough to answer or the agent must
        search and read further (for example a cited article the results do not include); the
        result's route field says which and why. hybrid or dense is a single
        retrieve-then-answer pass; hybrid+rerank adds a cross-encoder reranking of a wider
        candidate pool for better precision; agentic always lets the model search and read
        iteratively (max_steps caps its turns); long-context sends the whole corpus to the model
        in one call, the costly baseline (refused when it exceeds LONG_CONTEXT_MAX_TOKENS).
        profile selects the index: plain (default) or contextual, whose chunks carry a
        model-written context; contextual works only on a corpus ingested with that profile
        and combines with every strategy.
        """
        with _tool_errors():
            request = AskRequest(
                question=question,
                corpus_id=corpus_id,
                strategy=strategy,
                profile=profile,
                max_steps=max_steps,
            )
            with open_connection() as conn:
                get_corpus(conn, corpus_id)  # unknown corpus: fail before any run exists
            result = ask_wf(request)
            out = TypeAdapter(AskResult).dump_python(result, mode="json")
            if strategy == "long-context":
                # Every chunk of the corpus, all with score 0: noise in the caller's context.
                out["context_chunks"] = len(out["retrieved"])
                out["retrieved"] = []
            return out

    return mcp
