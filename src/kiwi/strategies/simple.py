"""Dense-only and hybrid (dense + BM25, RRF-fused) retrieval."""

import psycopg

from kiwi.domain import Corpus, ScoredChunk
from kiwi.inference.base import Embedder, Usage
from kiwi.store.search import dense_search, keyword_search, rrf_fuse
from kiwi.strategies.base import AskRequest

CANDIDATES = 30


def _embed_question(embedder: Embedder, question: str) -> tuple[list[float], Usage]:
    vectors, usage = embedder.embed([question])
    return vectors[0], usage


class DenseStrategy:
    name = "dense"

    def retrieve(
        self, conn: psycopg.Connection, req: AskRequest, corpus: Corpus, embedder: Embedder
    ) -> tuple[list[ScoredChunk], Usage]:
        vector, usage = _embed_question(embedder, req.question)
        return dense_search(conn, corpus.id, req.profile, vector, req.top_k), usage


class HybridStrategy:
    name = "hybrid"

    def retrieve(
        self, conn: psycopg.Connection, req: AskRequest, corpus: Corpus, embedder: Embedder
    ) -> tuple[list[ScoredChunk], Usage]:
        vector, usage = _embed_question(embedder, req.question)
        dense = dense_search(conn, corpus.id, req.profile, vector, CANDIDATES)
        keyword = keyword_search(
            conn, corpus.id, req.profile, req.question, corpus.language, CANDIDATES
        )
        return rrf_fuse([dense, keyword], k=req.top_k), usage
