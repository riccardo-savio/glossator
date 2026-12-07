"""Domain models and deterministic identifiers for glossator.

Section keys (``Section.key`` / ``ParsedSection.key``) identify a section inside its
document. They are stable across re-ingestion of the same source:

- ``recital-47``            recital number 47
- ``chapter-II``            chapter, roman numeral
- ``chapter-II/section-1``  section inside a chapter (nested key)
- ``art-6``                 article; always top-level, even when nested in chapters/sections
- ``art-6/par-1``           paragraph of an article
- ``art-6/par-1/pt-a``      point of a paragraph
- ``annex-III``             annex, roman numeral

The hierarchy lives in ``parent_key``, not in the key of articles.

Ids are UUIDv5 values derived from a fixed project namespace, so the same input always
yields the same id. Composite names are joined with the ASCII unit separator (U+001F),
which cannot appear in normal text, so different field splits cannot collide.
"""

import uuid
from typing import Literal

from pydantic import BaseModel

Language = Literal["it", "en"]
SectionKind = Literal[
    "recital", "chapter", "section", "article", "paragraph", "point", "annex", "passage"
]

# The project was called glossa: the namespace keeps that name so ids stay stable.
GLOSSATOR_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/glossa-rag")
_SEP = "\x1f"


class Corpus(BaseModel):
    id: str
    name: str
    language: Language


class ParsedSection(BaseModel):
    key: str
    kind: SectionKind
    label: str
    heading: str
    text: str
    parent_key: str | None
    ordinal: int


class ParsedDocument(BaseModel):
    title: str
    sections: list[ParsedSection]


class Section(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    parent_id: uuid.UUID | None
    key: str
    kind: SectionKind
    label: str
    heading: str
    text: str
    ordinal: int


class SectionRef(BaseModel):
    src_section_id: uuid.UUID
    raw: str
    target_key: str | None
    external: bool


class Chunk(BaseModel):
    id: uuid.UUID
    section_id: uuid.UUID
    document_id: uuid.UUID
    corpus_id: str
    profile: str
    ordinal: int
    heading: str
    text: str
    context: str | None = None

    def index_text(self) -> str:
        """The text that is indexed (BM25 field and embedding input) for this chunk."""
        return self.heading + "\n" + (self.context + "\n" if self.context else "") + self.text


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


def document_id(corpus_id: str, source: str) -> uuid.UUID:
    """Id of a document, derived from its corpus and source identifier."""
    return uuid.uuid5(GLOSSATOR_NAMESPACE, f"document{_SEP}{corpus_id}{_SEP}{source}")


def section_id(document_id: uuid.UUID, key: str) -> uuid.UUID:
    """Id of a section, derived from its document and section key."""
    return uuid.uuid5(GLOSSATOR_NAMESPACE, f"section{_SEP}{document_id}{_SEP}{key}")


def chunk_id(section_id: uuid.UUID, profile: str, ordinal: int) -> uuid.UUID:
    """Id of a chunk, derived from its section, chunking profile and ordinal."""
    return uuid.uuid5(GLOSSATOR_NAMESPACE, f"chunk{_SEP}{section_id}{_SEP}{profile}{_SEP}{ordinal}")


def build_sections(document_id: uuid.UUID, parsed: ParsedDocument) -> list[Section]:
    """Turn parsed sections into ``Section`` rows with deterministic ids and resolved parents."""
    return [
        Section(
            id=section_id(document_id, p.key),
            document_id=document_id,
            parent_id=section_id(document_id, p.parent_key) if p.parent_key is not None else None,
            key=p.key,
            kind=p.kind,
            label=p.label,
            heading=p.heading,
            text=p.text,
            ordinal=p.ordinal,
        )
        for p in parsed.sections
    ]
