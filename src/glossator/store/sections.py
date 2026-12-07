"""Section navigation queries: tree walks, subtree chunks and resolved cross-references."""

from dataclasses import dataclass
from uuid import UUID

import psycopg

from glossator.chunking import _heading as chunk_heading
from glossator.domain import Chunk, Section
from glossator.errors import NotFoundError
from glossator.store.repository import CHUNK_COLS, SECTION_COLS, row_to_chunk, row_to_section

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


def section_keys(conn: psycopg.Connection, corpus_id: str) -> set[str]:
    """Keys of every section of a corpus (keys are unique per document, not per corpus)."""
    rows = conn.execute(
        "SELECT DISTINCT s.key FROM sections s JOIN documents d ON d.id = s.document_id"
        " WHERE d.corpus_id = %s",
        (corpus_id,),
    ).fetchall()
    return {r[0] for r in rows}


def section_text_tree(conn: psycopg.Connection, section_id: UUID) -> str:
    """Label, heading and text of a section and its descendants, in document order."""
    rows = conn.execute(
        _SUBTREE + " SELECT s.label, s.heading, s.text FROM sections s"
        " JOIN tree t ON s.id = t.id ORDER BY t.position",
        {"sid": section_id},
    ).fetchall()
    blocks = []
    for label, heading, text in rows:
        title = " ".join(p for p in (label, heading) if p)
        blocks.append("\n".join(p for p in (title, text) if p))
    return "\n\n".join(blocks)


def corpus_articles(conn: psycopg.Connection, corpus_id: str) -> list[Section]:
    """Sections of kind ``article`` of a corpus, ordered by key."""
    rows = conn.execute(
        f"SELECT {_qualified(SECTION_COLS, 's')} FROM sections s"
        " JOIN documents d ON d.id = s.document_id"
        " WHERE d.corpus_id = %s AND s.kind = 'article' ORDER BY s.key",
        (corpus_id,),
    ).fetchall()
    return [row_to_section(r) for r in rows]


def articles_with_references(
    conn: psycopg.Connection, corpus_id: str
) -> list[tuple[Section, Section]]:
    """Pairs (article, other article it cites), resolved and distinct, ordered by key.

    A reference into a paragraph or point counts for the article that contains it.
    """
    rows = conn.execute(
        f"SELECT DISTINCT {_qualified(SECTION_COLS, 'a')}, {_qualified(SECTION_COLS, 't')}"
        " FROM sections a"
        " JOIN documents d ON d.id = a.document_id"
        " JOIN sections src ON src.document_id = a.document_id"
        "  AND (src.key = a.key OR src.key LIKE a.key || '/%%')"
        " JOIN section_refs r ON r.src_section_id = src.id"
        " JOIN sections dst ON dst.id = r.dst_section_id"
        " JOIN sections t ON t.document_id = dst.document_id AND t.kind = 'article'"
        "  AND (dst.key = t.key OR dst.key LIKE t.key || '/%%')"
        " WHERE d.corpus_id = %s AND a.kind = 'article' AND NOT r.external AND t.id <> a.id"
        " ORDER BY a.key, t.key",
        (corpus_id,),
    ).fetchall()
    return [(row_to_section(r[:9]), row_to_section(r[9:])) for r in rows]


def section_keys_for_chunks(conn: psycopg.Connection, chunk_ids: list[str]) -> dict[str, str]:
    """Chunk id -> key of the section the chunk belongs to (unknown ids are left out)."""
    if not chunk_ids:
        return {}
    rows = conn.execute(
        "SELECT c.id, s.key FROM chunks c JOIN sections s ON s.id = c.section_id"
        " WHERE c.id = ANY(%s::uuid[])",
        (chunk_ids,),
    ).fetchall()
    return {str(cid): key for cid, key in rows}


_KEY_PART_WORDS = {"it": ("paragrafo {}", "lettera {})"), "en": ("paragraph {}", "point ({})")}


def _key_part_label(part: str, language: str) -> str:
    paragraph, point = _KEY_PART_WORDS.get(language, _KEY_PART_WORDS["en"])
    kind, _, value = part.partition("-")
    if kind == "par":
        return paragraph.format(value)
    if kind == "pt":
        return point.format(value)
    return part


def uncovered_references(conn: psycopg.Connection, chunk_ids: list[str], limit: int) -> list[str]:
    """Readable names of the sections the given chunks cite and no given chunk covers.

    References are the resolved internal ones whose source is the section of a given chunk
    or a descendant of it. A target is covered when a given chunk's section, in the same
    document, has the target's key, a key under it or a key above it (``art-6`` covers
    ``art-6/par-2`` and the other way round; ``art-6/par-1`` does not cover ``art-6/par-2``).
    Names are the heading of the closest section with chunks at or above the target, followed
    by the rest of the target's key ("..., paragrafo 1, lettera c)"); document order, at most
    ``limit``.
    """
    if not chunk_ids:
        return []
    rows = conn.execute(
        "WITH RECURSIVE retrieved AS ("
        "  SELECT DISTINCT s.id, s.key, s.document_id FROM chunks c"
        "  JOIN sections s ON s.id = c.section_id WHERE c.id = ANY(%(ids)s::uuid[])),"
        " src AS ("
        "  SELECT id FROM retrieved"
        "  UNION SELECT s.id FROM sections s JOIN src ON s.parent_id = src.id),"
        " targets AS ("
        "  SELECT DISTINCT d.id, d.key, d.document_id, d.position FROM section_refs r"
        "  JOIN src ON r.src_section_id = src.id"
        "  JOIN sections d ON d.id = r.dst_section_id"
        "  WHERE NOT r.external AND NOT EXISTS ("
        "   SELECT 1 FROM retrieved x WHERE x.document_id = d.document_id"
        "   AND (x.key = d.key OR x.key LIKE d.key || '/%%' OR d.key LIKE x.key || '/%%')))"
        f" SELECT {_qualified(SECTION_COLS, 'ts')}, doc.title, h.key, h.heading, co.language"
        " FROM targets t JOIN sections ts ON ts.id = t.id"
        " JOIN documents doc ON doc.id = t.document_id"
        " JOIN corpora co ON co.id = doc.corpus_id"
        " LEFT JOIN LATERAL ("
        "  SELECT a.key, c.heading FROM sections a JOIN chunks c ON c.section_id = a.id"
        "  WHERE a.document_id = t.document_id"
        "  AND (t.key = a.key OR t.key LIKE a.key || '/%%')"
        "  ORDER BY length(a.key) DESC LIMIT 1) h ON true"
        " ORDER BY t.document_id, t.position LIMIT %(limit)s",
        {"ids": chunk_ids, "limit": limit},
    ).fetchall()
    labels = []
    for row in rows:
        target = row_to_section(row[:9])
        title, base_key, heading, language = row[9:]
        if base_key is None:  # no chunks at or above the target: name it from the section
            labels.append(chunk_heading(target, None, title or ""))
            continue
        rest = [p for p in target.key[len(base_key) :].split("/") if p]
        labels.append(", ".join([heading, *(_key_part_label(p, language) for p in rest)]))
    return labels
