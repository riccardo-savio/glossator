"""Persistence for corpora, documents, sections, references and chunks."""

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

import psycopg

from glossator.domain import Chunk, Corpus, Language, Section, SectionRef
from glossator.errors import NotFoundError
from glossator.inference.base import Usage

CHUNK_COLS = "id, section_id, document_id, corpus_id, profile, ordinal, heading, text, context"


@dataclass(frozen=True)
class IndexCounts:
    """What is stored for a document: sections and refs, chunks of one profile.

    ``up_to_date``: the sections were built from the document's current raw content.
    """

    up_to_date: bool
    sections: int
    refs: int
    chunks: int
    missing_embeddings: int
    missing_contexts: int


def vector_literal(vector: list[float]) -> str:
    """pgvector text form of a vector, to be bound as a parameter and cast with ``::vector``."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def row_to_chunk(row: tuple) -> Chunk:
    """Build a Chunk from a row selected in ``CHUNK_COLS`` order."""
    return Chunk(
        id=row[0],
        section_id=row[1],
        document_id=row[2],
        corpus_id=row[3],
        profile=row[4],
        ordinal=row[5],
        heading=row[6] or "",
        text=row[7],
        context=row[8],
    )


SECTION_COLS = "id, document_id, parent_id, key, kind, label, heading, text, ordinal"


def row_to_section(row: tuple) -> Section:
    """Build a Section from a row selected in ``SECTION_COLS`` order."""
    return Section(
        id=row[0],
        document_id=row[1],
        parent_id=row[2],
        key=row[3],
        kind=row[4],
        label=row[5] or "",
        heading=row[6] or "",
        text=row[7],
        ordinal=row[8],
    )


def upsert_corpus(conn: psycopg.Connection, corpus: Corpus) -> None:
    conn.execute(
        "INSERT INTO corpora (id, name, language) VALUES (%s, %s, %s) "
        "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name, language = EXCLUDED.language",
        (corpus.id, corpus.name, corpus.language),
    )


def get_corpus(conn: psycopg.Connection, corpus_id: str) -> Corpus:
    row = conn.execute(
        "SELECT id, name, language FROM corpora WHERE id = %s", (corpus_id,)
    ).fetchone()
    if row is None:
        raise NotFoundError(f"corpus not found: {corpus_id}")
    return Corpus(id=row[0], name=row[1], language=row[2])


def list_corpora(conn: psycopg.Connection) -> list[Corpus]:
    rows = conn.execute("SELECT id, name, language FROM corpora ORDER BY id").fetchall()
    return [Corpus(id=r[0], name=r[1], language=r[2]) for r in rows]


def corpus_profiles(conn: psycopg.Connection, corpus_id: str) -> dict[str, int]:
    """Chunk count per indexed profile of a corpus, ordered by profile name."""
    rows = conn.execute(
        "SELECT profile, count(*) FROM chunks WHERE corpus_id = %s"
        " GROUP BY profile ORDER BY profile",
        (corpus_id,),
    ).fetchall()
    return {r[0]: r[1] for r in rows}


def save_document(
    conn: psycopg.Connection,
    doc_id: UUID,
    corpus_id: str,
    source: str,
    title: str,
    raw: str,
    content_hash: str,
) -> bool:
    """Insert or update a document; return False (no write) if ``content_hash`` is unchanged.

    ``content_hash`` fingerprints the parsed content (see ``content_fingerprint``), not
    the raw HTML, which carries volatile markup.
    """
    row = conn.execute("SELECT content_hash FROM documents WHERE id = %s", (doc_id,)).fetchone()
    if row is not None and row[0] == content_hash:
        return False
    conn.execute(
        "INSERT INTO documents (id, corpus_id, source, title, content_hash, raw) "
        "VALUES (%s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, "
        "content_hash = EXCLUDED.content_hash, raw = EXCLUDED.raw",
        (doc_id, corpus_id, source, title, content_hash, raw),
    )
    return True


def load_raw(conn: psycopg.Connection, doc_id: UUID) -> str:
    row = conn.execute("SELECT raw FROM documents WHERE id = %s", (doc_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"document not found: {doc_id}")
    return row[0]


def replace_sections(
    conn: psycopg.Connection, doc_id: UUID, sections: list[Section], refs: list[SectionRef]
) -> None:
    """Atomically replace a document's sections and refs (cascades to its chunks).

    Also marks the document's current content as indexed (``indexed_hash``).
    """
    with conn.transaction():
        conn.execute("DELETE FROM sections WHERE document_id = %s", (doc_id,))
        conn.execute("UPDATE documents SET indexed_hash = content_hash WHERE id = %s", (doc_id,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO sections (id, document_id, parent_id, key, kind, label, heading,"
                " text, ordinal, position) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        s.id,
                        doc_id,
                        s.parent_id,
                        s.key,
                        s.kind,
                        s.label,
                        s.heading,
                        s.text,
                        s.ordinal,
                        pos,
                    )
                    for pos, s in enumerate(sections)
                ],
            )
            cur.executemany(
                "INSERT INTO section_refs (src_section_id, raw, target_key, external)"
                " VALUES (%s, %s, %s, %s)",
                [(r.src_section_id, r.raw, r.target_key, r.external) for r in refs],
            )
        conn.execute(
            "UPDATE section_refs r SET dst_section_id = d.id "
            "FROM sections s, sections d "
            "WHERE r.src_section_id = s.id AND s.document_id = %s "
            "AND d.document_id = s.document_id AND d.key = r.target_key AND NOT r.external",
            (doc_id,),
        )


def load_sections(conn: psycopg.Connection, doc_id: UUID) -> list[Section]:
    rows = conn.execute(
        f"SELECT {SECTION_COLS} FROM sections WHERE document_id = %s ORDER BY position",
        (doc_id,),
    ).fetchall()
    return [row_to_section(r) for r in rows]


def replace_chunks(
    conn: psycopg.Connection,
    doc_id: UUID,
    profile: str,
    chunks: list[Chunk],
    language: Language,
) -> None:
    """Atomically replace a document's chunks for a profile; embeddings start as NULL."""
    column = "text_it" if language == "it" else "text_en"
    with conn.transaction():
        conn.execute(
            "DELETE FROM chunks WHERE document_id = %s AND profile = %s", (doc_id, profile)
        )
        conn.execute(
            "DELETE FROM index_costs WHERE document_id = %s AND profile = %s", (doc_id, profile)
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (id, section_id, document_id, corpus_id, profile, ordinal,"
                f" heading, text, context, {column})"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        c.id,
                        c.section_id,
                        c.document_id,
                        c.corpus_id,
                        c.profile,
                        c.ordinal,
                        c.heading,
                        c.text,
                        c.context,
                        c.index_text(),
                    )
                    for c in chunks
                ],
            )


def chunks_missing_embedding(
    conn: psycopg.Connection, doc_id: UUID, profile: str, limit: int
) -> list[Chunk]:
    rows = conn.execute(
        f"SELECT {CHUNK_COLS} FROM chunks "
        "WHERE document_id = %s AND profile = %s AND embedding IS NULL "
        "ORDER BY section_id, ordinal LIMIT %s",
        (doc_id, profile, limit),
    ).fetchall()
    return [row_to_chunk(r) for r in rows]


def load_chunks(conn: psycopg.Connection, doc_id: UUID, profile: str) -> list[Chunk]:
    rows = conn.execute(
        f"SELECT {CHUNK_COLS} FROM chunks WHERE document_id = %s AND profile = %s "
        "ORDER BY section_id, ordinal",
        (doc_id, profile),
    ).fetchall()
    return [row_to_chunk(r) for r in rows]


def chunks_missing_context(conn: psycopg.Connection, doc_id: UUID, profile: str) -> list[Chunk]:
    rows = conn.execute(
        f"SELECT {CHUNK_COLS} FROM chunks "
        "WHERE document_id = %s AND profile = %s AND context IS NULL "
        "ORDER BY section_id, ordinal",
        (doc_id, profile),
    ).fetchall()
    return [row_to_chunk(r) for r in rows]


def section_top_keys(conn: psycopg.Connection, doc_id: UUID) -> dict[UUID, str]:
    """Section id -> its key up to the first '/' (the top-level section it belongs to)."""
    rows = conn.execute(
        "SELECT id, split_part(key, '/', 1) FROM sections WHERE document_id = %s", (doc_id,)
    ).fetchall()
    return dict(rows)


def document_title(conn: psycopg.Connection, doc_id: UUID) -> str:
    row = conn.execute("SELECT title FROM documents WHERE id = %s", (doc_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"document {doc_id} not found")
    return row[0]


def set_chunk_context(
    conn: psycopg.Connection, chunk_id: UUID, context: str, language: Language
) -> None:
    """Store a chunk's context, refresh its BM25 field and clear its (now stale) embedding."""
    column = "text_it" if language == "it" else "text_en"
    row = conn.execute(f"SELECT {CHUNK_COLS} FROM chunks WHERE id = %s", (chunk_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"chunk {chunk_id} not found")
    chunk = row_to_chunk(row).model_copy(update={"context": context})
    conn.execute(
        f"UPDATE chunks SET context = %s, {column} = %s, embedding = NULL WHERE id = %s",
        (context, chunk.index_text(), chunk_id),
    )


def set_embeddings(conn: psycopg.Connection, items: list[tuple[UUID, list[float]]]) -> None:
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
            [(vector_literal(vec), cid) for cid, vec in items],
        )


def index_counts(conn: psycopg.Connection, doc_id: UUID, profile: str) -> IndexCounts:
    row = conn.execute(
        "SELECT coalesce((SELECT indexed_hash = content_hash FROM documents"
        "  WHERE id = %(doc)s), false),"
        " (SELECT count(*) FROM sections WHERE document_id = %(doc)s),"
        " (SELECT count(*) FROM section_refs r JOIN sections s ON s.id = r.src_section_id"
        "  WHERE s.document_id = %(doc)s),"
        " (SELECT count(*) FROM chunks WHERE document_id = %(doc)s AND profile = %(profile)s),"
        " (SELECT count(*) FROM chunks WHERE document_id = %(doc)s AND profile = %(profile)s"
        "  AND embedding IS NULL),"
        " (SELECT count(*) FROM chunks WHERE document_id = %(doc)s AND profile = %(profile)s"
        "  AND context IS NULL)",
        {"doc": doc_id, "profile": profile},
    ).fetchone()
    return IndexCounts(*row)


def add_index_cost(
    conn: psycopg.Connection,
    doc_id: UUID,
    profile: str,
    kind: Literal["embed", "context"],
    usage: Usage,
) -> None:
    """Add ``usage`` to the stored index cost of (document, profile, kind)."""
    conn.execute(
        "INSERT INTO index_costs (document_id, profile, kind, prompt_tokens,"
        " completion_tokens, calls) VALUES (%s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (document_id, profile, kind) DO UPDATE SET "
        "prompt_tokens = index_costs.prompt_tokens + EXCLUDED.prompt_tokens, "
        "completion_tokens = index_costs.completion_tokens + EXCLUDED.completion_tokens, "
        "calls = index_costs.calls + EXCLUDED.calls",
        (doc_id, profile, kind, usage.prompt_tokens, usage.completion_tokens, usage.calls),
    )


def corpus_index_costs(conn: psycopg.Connection, corpus_id: str) -> dict[str, dict[str, Usage]]:
    """Index cost of a corpus: profile -> kind -> usage summed over its documents."""
    rows = conn.execute(
        "SELECT c.profile, c.kind, sum(c.prompt_tokens), sum(c.completion_tokens), sum(c.calls) "
        "FROM index_costs c JOIN documents d ON d.id = c.document_id "
        "WHERE d.corpus_id = %s GROUP BY c.profile, c.kind",
        (corpus_id,),
    ).fetchall()
    costs: dict[str, dict[str, Usage]] = {}
    for profile, kind, prompt, completion, calls in rows:
        costs.setdefault(profile, {})[kind] = Usage(int(prompt), int(completion), int(calls))
    return costs


def corpus_profile_chunks(conn: psycopg.Connection, corpus_id: str, profile: str) -> int:
    """Number of chunks a corpus has under an index profile."""
    row = conn.execute(
        "SELECT count(*) FROM chunks WHERE corpus_id = %s AND profile = %s", (corpus_id, profile)
    ).fetchone()
    return int(row[0])


def corpus_has_source(conn: psycopg.Connection, corpus_id: str, source: str) -> bool:
    """Whether a corpus has a document ingested from exactly this source."""
    row = conn.execute(
        "SELECT 1 FROM documents WHERE corpus_id = %s AND source = %s LIMIT 1", (corpus_id, source)
    ).fetchone()
    return row is not None


def corpus_profile_incomplete(conn: psycopg.Connection, corpus_id: str, profile: str) -> int:
    """Chunks of a corpus under a profile that are not fully indexed.

    Missing an embedding, or (profile ``contextual``) missing a context.
    """
    row = conn.execute(
        "SELECT count(*) FROM chunks WHERE corpus_id = %s AND profile = %s "
        "AND (embedding IS NULL OR (%s AND context IS NULL))",
        (corpus_id, profile, profile == "contextual"),
    ).fetchone()
    return int(row[0])


def chunks_by_ids(conn: psycopg.Connection, ids: list[str]) -> list[Chunk]:
    """The chunks with these ids, in the order given; unknown ids are skipped."""
    if not ids:
        return []
    rows = conn.execute(
        f"SELECT {CHUNK_COLS} FROM chunks WHERE id = ANY(%s::uuid[])", (ids,)
    ).fetchall()
    found = {str(r[0]): row_to_chunk(r) for r in rows}
    return [found[i] for i in ids if i in found]


def corpus_chunks_in_order(conn: psycopg.Connection, corpus_id: str, profile: str) -> list[Chunk]:
    """Every chunk of the corpus in this profile, in reading order: document source, section
    position in the document, chunk ordinal within the section."""
    cols = ", ".join(f"c.{col}" for col in CHUNK_COLS.split(", "))
    rows = conn.execute(
        f"SELECT {cols} FROM chunks c"
        " JOIN sections s ON s.id = c.section_id"
        " JOIN documents d ON d.id = c.document_id"
        " WHERE c.corpus_id = %s AND c.profile = %s"
        " ORDER BY d.source, s.position, c.ordinal",
        (corpus_id, profile),
    ).fetchall()
    return [row_to_chunk(r) for r in rows]
