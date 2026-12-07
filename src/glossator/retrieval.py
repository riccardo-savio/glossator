"""Shared chunk search used by the strategies, the agent tools and the MCP server."""

from typing import Literal

import psycopg

from glossator.domain import Corpus, ScoredChunk
from glossator.inference.base import Embedder, Usage
from glossator.store.search import dense_search, keyword_search, rrf_fuse

SearchMode = Literal["dense", "keyword", "hybrid"]

CANDIDATES = 30


def search_chunks(
    conn: psycopg.Connection,
    corpus: Corpus,
    profile: str,
    query: str,
    mode: SearchMode,
    k: int,
    embedder: Embedder,
) -> tuple[list[ScoredChunk], Usage]:
    """Search one corpus; only ``dense`` and ``hybrid`` call the embedder."""
    if mode == "keyword":
        return keyword_search(conn, corpus.id, profile, query, corpus.language, k), Usage()
    vectors, usage = embedder.embed([query])
    if mode == "dense":
        return dense_search(conn, corpus.id, profile, vectors[0], k), usage
    dense = dense_search(conn, corpus.id, profile, vectors[0], CANDIDATES)
    keyword = keyword_search(conn, corpus.id, profile, query, corpus.language, CANDIDATES)
    return rrf_fuse([dense, keyword], k=k), usage
