"""Dense-only and hybrid (dense + BM25, RRF-fused) retrieval."""

import psycopg

from kiwi.domain import Corpus, ScoredChunk
from kiwi.inference.base import Embedder, Usage
from kiwi.retrieval import search_chunks
from kiwi.strategies.base import AskRequest


class DenseStrategy:
    name = "dense"

    def retrieve(
        self, conn: psycopg.Connection, req: AskRequest, corpus: Corpus, embedder: Embedder
    ) -> tuple[list[ScoredChunk], Usage]:
        return search_chunks(conn, corpus, req.profile, req.question, "dense", req.top_k, embedder)


class HybridStrategy:
    name = "hybrid"

    def retrieve(
        self, conn: psycopg.Connection, req: AskRequest, corpus: Corpus, embedder: Embedder
    ) -> tuple[list[ScoredChunk], Usage]:
        return search_chunks(conn, corpus, req.profile, req.question, "hybrid", req.top_k, embedder)
