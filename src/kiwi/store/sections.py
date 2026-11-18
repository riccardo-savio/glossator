"""Section navigation queries: tree walks, subtree chunks and resolved cross-references."""

from dataclasses import dataclass
from uuid import UUID

import psycopg

from kiwi.domain import Chunk, Section
from kiwi.errors import NotFoundError
from kiwi.store.repository import CHUNK_COLS, SECTION_COLS, row_to_chunk, row_to_section

_SUBTREE = (
    "WITH RECURSIVE tree AS ("
    " SELECT id, position FROM sections WHERE id = %(sid)s"
    " UNION ALL"
    " SELECT s.id, s.position FROM sections s JOIN tree t ON s.parent_id = t.id)"
)


@dataclass(frozen=True)
class ResolvedRef:
    raw: str
    target: Section


def _qualified(cols: str, alias: str) -> str:
    return ", ".join(f"{alias}.{c.strip()}" for c in cols.split(","))


def get_section(conn: psycopg.Connection, corpus_id: str, section_id: UUID) -> Section:
    """Fetch a section, hiding sections of documents that belong to another corpus."""
    row = conn.execute(
        f"SELECT {_qualified(SECTION_COLS, 's')} FROM sections s "
        "JOIN documents d ON d.id = s.document_id WHERE s.id = %s AND d.corpus_id = %s",
        (section_id, corpus_id),
    ).fetchone()
    if row is None:
        raise NotFoundError(f"section not found: {section_id}")
    return row_to_section(row)


def section_id_of_chunk(conn: psycopg.Connection, corpus_id: str, chunk_id: UUID) -> UUID | None:
    """Section a chunk of this corpus belongs to; None if no such chunk in the corpus."""
    row = conn.execute(
        "SELECT section_id FROM chunks WHERE id = %s AND corpus_id = %s", (chunk_id, corpus_id)
    ).fetchone()
    return row[0] if row else None


def ancestors(conn: psycopg.Connection, section_id: UUID) -> list[Section]:
    """Ancestors of a section, from its parent up to the root."""
    rows = conn.execute(
        "WITH RECURSIVE up AS ("
        " SELECT parent_id, 0 AS depth FROM sections WHERE id = %s"
        " UNION ALL"
        " SELECT s.parent_id, u.depth + 1 FROM sections s JOIN up u ON s.id = u.parent_id)"
        f" SELECT {_qualified(SECTION_COLS, 's')} FROM up u JOIN sections s ON s.id = u.parent_id"
        " ORDER BY u.depth",
        (section_id,),
    ).fetchall()
    return [row_to_section(r) for r in rows]


def child_sections(conn: psycopg.Connection, section_id: UUID) -> list[Section]:
    rows = conn.execute(
        f"SELECT {SECTION_COLS} FROM sections WHERE parent_id = %s ORDER BY position",
        (section_id,),
    ).fetchall()
    return [row_to_section(r) for r in rows]


def section_chunks(conn: psycopg.Connection, section_id: UUID, profile: str) -> list[Chunk]:
    """Chunks of a section and all its descendants, in document order."""
    rows = conn.execute(
        _SUBTREE + f" SELECT {_qualified(CHUNK_COLS, 'c')} FROM chunks c"
        " JOIN tree t ON c.section_id = t.id WHERE c.profile = %(profile)s"
        " ORDER BY t.position, c.ordinal",
        {"sid": section_id, "profile": profile},
    ).fetchall()
    return [row_to_chunk(r) for r in rows]


def outgoing_references(conn: psycopg.Connection, section_id: UUID) -> list[ResolvedRef]:
    """Resolved internal references cited in the subtree, one per target section."""
    rows = conn.execute(
        _SUBTREE + f" SELECT * FROM ("
        f" SELECT DISTINCT ON (d.id) r.raw, {_qualified(SECTION_COLS, 'd')}, d.position"
        " FROM section_refs r JOIN tree t ON r.src_section_id = t.id"
        " JOIN sections d ON d.id = r.dst_section_id"
        " WHERE NOT r.external ORDER BY d.id, t.position) x ORDER BY position",
        {"sid": section_id},
    ).fetchall()
    return [ResolvedRef(raw=r[0], target=row_to_section(r[1:10])) for r in rows]


def corpus_has_references(conn: psycopg.Connection, corpus_id: str) -> bool:
    row = conn.execute(
        "SELECT EXISTS (SELECT 1 FROM section_refs r"
        " JOIN sections s ON s.id = r.src_section_id"
        " JOIN documents d ON d.id = s.document_id"
        " WHERE d.corpus_id = %s AND r.dst_section_id IS NOT NULL AND NOT r.external)",
        (corpus_id,),
    ).fetchone()
    return bool(row and row[0])
