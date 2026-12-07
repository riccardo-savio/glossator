"""Structure-aware chunking of legal sections.

One chunk per paragraph (its points are merged in), per recital, per annex, and per article
without paragraphs. An article that has paragraphs and its own introductory text gets an
extra chunk for that text. Chapters and sections produce no chunks. Texts above the token
budget are split at sentence boundaries (whitespace as a fallback) without overlap; all
parts of a split share the section id and heading, and ``ordinal`` is the part index.
"""

import re
import uuid
from functools import cache

import tiktoken

from glossator.domain import Chunk, Section, chunk_id

_OWNER_KINDS = {"article", "paragraph", "recital", "annex", "passage"}
_SENTENCE_BREAK = re.compile(r"((?<=[.;!?])\s+|\n)")


@cache
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """Number of ``o200k_base`` tokens in ``text``."""
    return len(_encoder().encode(text))


def _split_oversized(sentence: str, max_tokens: int) -> list[str]:
    """Split one over-budget sentence on whitespace; hard-split a single over-budget word."""
    parts: list[str] = []
    current = ""
    for word in sentence.split():
        candidate = f"{current} {word}" if current else word
        if count_tokens(candidate) <= max_tokens:
            current = candidate
            continue
        if current:
            parts.append(current)
        current = word
        if count_tokens(word) > max_tokens:
            tokens = _encoder().encode(word)
            pieces = [
                _encoder().decode(tokens[i : i + max_tokens])
                for i in range(0, len(tokens), max_tokens)
            ]
            parts.extend(pieces[:-1])
            current = pieces[-1]
    if current:
        parts.append(current)
    return parts


def split_text(text: str, max_tokens: int) -> list[str]:
    """Split ``text`` into parts of at most ``max_tokens`` tokens, at sentence boundaries."""
    if count_tokens(text) <= max_tokens:
        return [text]
    pieces = _SENTENCE_BREAK.split(text)  # alternating: sentence, separator, sentence, ...
    units = [
        (pieces[i], pieces[i + 1] if i + 1 < len(pieces) else "") for i in range(0, len(pieces), 2)
    ]
    parts: list[str] = []
    current = ""
    for sentence, sep in units:
        if not sentence:
            continue
        candidate = current + sentence
        if current and count_tokens(candidate) > max_tokens:
            parts.append(current.strip())
            current = ""
            candidate = sentence
        if count_tokens(candidate) > max_tokens:
            parts.extend(_split_oversized(sentence, max_tokens))
            current = ""
        else:
            current = candidate + sep
    if current.strip():
        parts.append(current.strip())
    return [p for p in parts if p]


def _clean_label(label: str) -> str:
    return label.strip().strip("()").rstrip(".").strip()


def _titlecase_first(label: str) -> str:
    """'ALLEGATO III' -> 'Allegato III' (only the first word is changed)."""
    first, _, rest = label.partition(" ")
    return f"{first.capitalize()} {rest}".strip() if first.isupper() and rest else label


def _heading(sec: Section, parent: Section | None, doc_title: str) -> str:
    label = _clean_label(sec.label)
    if sec.kind in ("article", "annex"):
        base = _titlecase_first(label)
        return f"{doc_title} — {base} ({sec.heading})" if sec.heading else f"{doc_title} — {base}"
    if sec.kind == "passage":
        return sec.heading
    if sec.kind == "recital":
        return f"{doc_title} — Considerando {label}"
    parent_part = _heading(parent, None, doc_title) if parent else doc_title
    return f"{parent_part}, paragrafo {label}"


def chunk_sections(
    sections: list[Section], corpus_id: str, doc_title: str, profile: str, max_tokens: int = 512
) -> list[Chunk]:
    """Chunk a document's sections; see the module docstring for the rules."""
    by_id = {s.id: s for s in sections}

    def owner(sec: Section) -> Section | None:
        cur = by_id.get(sec.parent_id) if sec.parent_id else None
        while cur is not None and cur.kind not in _OWNER_KINDS:
            cur = by_id.get(cur.parent_id) if cur.parent_id else None
        return cur

    points: dict[uuid.UUID, list[Section]] = {}
    for sec in (s for s in sections if s.kind == "point"):  # document order
        if (o := owner(sec)) is not None:
            points.setdefault(o.id, []).append(sec)

    chunks: list[Chunk] = []
    for sec in sections:
        if sec.kind not in _OWNER_KINDS:
            continue
        lines = [sec.text.strip()] if sec.text.strip() else []
        for pt in points.get(sec.id, []):
            if pt.text.strip():
                lines.append(f"{pt.label.strip()} {pt.text.strip()}")
        if not lines:
            continue
        heading = _heading(sec, by_id.get(sec.parent_id) if sec.parent_id else None, doc_title)
        for i, part in enumerate(split_text("\n".join(lines), max_tokens)):
            chunks.append(
                Chunk(
                    id=chunk_id(sec.id, profile, i),
                    section_id=sec.id,
                    document_id=sec.document_id,
                    corpus_id=corpus_id,
                    profile=profile,
                    ordinal=i,
                    heading=heading,
                    text=part,
                )
            )
    return chunks
