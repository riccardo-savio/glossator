"""Dense (pgvector) and keyword (ParadeDB BM25) search, plus rank fusion."""

from uuid import UUID

import psycopg

from glossator.domain import Language, ScoredChunk
from glossator.store.repository import CHUNK_COLS, row_to_chunk, vector_literal

_COLS_C = ", ".join(f"c.{c.strip()}" for c in CHUNK_COLS.split(","))


def dense_search(
    conn: psycopg.Connection, corpus_id: str, profile: str, vector: list[float], k: int
) -> list[ScoredChunk]:
    """Top-k chunks by cosine similarity (higher is better); unembedded chunks are skipped."""
    if k <= 0:
        return []
    vec = vector_literal(vector)
    rows = conn.execute(
        f"SELECT {CHUNK_COLS}, 1 - (embedding <=> %s::vector) AS score FROM chunks "
        "WHERE corpus_id = %s AND profile = %s AND embedding IS NOT NULL "
        "ORDER BY embedding <=> %s::vector LIMIT %s",
        (vec, corpus_id, profile, vec, k),
    ).fetchall()
    return [ScoredChunk(chunk=row_to_chunk(r), score=float(r[9])) for r in rows]


def keyword_search(
    conn: psycopg.Connection,
    corpus_id: str,
    profile: str,
    query: str,
    language: Language,
    k: int,
) -> list[ScoredChunk]:
    """Top-k chunks by BM25 on the language's stemmed field (higher is better).

    ``|||`` is ParadeDB's match-disjunction operator: the bound string is tokenized with the
    field's analyzer and never parsed as query syntax, so quotes, colons and parentheses in
    user text are harmless.
    """
    if k <= 0 or not query.strip():
        return []
    column = "text_it" if language == "it" else "text_en"
    rows = conn.execute(
        f"SELECT {_COLS_C}, pdb.score(c.id) AS score FROM chunks c "
        f"WHERE c.{column} ||| %s AND c.corpus_id = %s AND c.profile = %s "
        "ORDER BY score DESC, c.id LIMIT %s",
        (query, corpus_id, profile, k),
    ).fetchall()
    return [ScoredChunk(chunk=row_to_chunk(r), score=float(r[9])) for r in rows]


def rrf_fuse(results: list[list[ScoredChunk]], k: int, rrf_k: int = 60) -> list[ScoredChunk]:
    """Reciprocal rank fusion of ranked lists, deduplicated by chunk id; score = fused score."""
    first: dict[UUID, ScoredChunk] = {}
    scores: dict[UUID, float] = {}
    for ranked in results:
        for rank, item in enumerate(ranked, start=1):
            cid = item.chunk.id
            first.setdefault(cid, item)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    order = sorted(scores, key=lambda cid: -scores[cid])
    return [ScoredChunk(chunk=first[cid].chunk, score=scores[cid]) for cid in order[:k]]
