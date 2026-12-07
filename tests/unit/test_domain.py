import uuid

import pytest
from pydantic import ValidationError

from glossator.domain import (
    Chunk,
    Corpus,
    ParsedDocument,
    ParsedSection,
    ScoredChunk,
    build_sections,
    chunk_id,
    document_id,
    section_id,
)


def test_ids_are_deterministic_and_distinct():
    d = document_id("gdpr", "eurlex:32016R0679")
    assert d == document_id("gdpr", "eurlex:32016R0679")
    assert section_id(d, "art-6") != section_id(d, "art-7")
    assert chunk_id(section_id(d, "art-6"), "plain", 0) != chunk_id(
        section_id(d, "art-6"), "contextual", 0
    )


def test_ids_are_uuid5_values():
    assert isinstance(document_id("gdpr", "x"), uuid.UUID)
    assert document_id("gdpr", "x").version == 5


def test_document_id_does_not_collide_across_field_splits():
    # Without an unambiguous separator, ("a", "b:c") and ("a:b", "c") would collide.
    assert document_id("a", "b:c") != document_id("a:b", "c")


def test_section_and_chunk_ids_depend_on_every_argument():
    d1 = document_id("gdpr", "src")
    d2 = document_id("gdpr", "other")
    assert section_id(d1, "art-6") != section_id(d2, "art-6")
    s = section_id(d1, "art-6")
    assert chunk_id(s, "plain", 0) != chunk_id(s, "plain", 1)
    assert chunk_id(s, "plain", 0) != chunk_id(section_id(d1, "art-7"), "plain", 0)


def test_corpus_rejects_unknown_language():
    with pytest.raises(ValidationError):
        Corpus(id="gdpr", name="GDPR", language="fr")


def test_parsed_section_rejects_unknown_kind():
    with pytest.raises(ValidationError):
        ParsedSection(
            key="art-6",
            kind="paragraph-x",
            label="Art. 6",
            heading="",
            text="",
            parent_key=None,
            ordinal=0,
        )


def test_parsed_document_holds_sections():
    sec = ParsedSection(
        key="art-6",
        kind="article",
        label="Art. 6",
        heading="Liceità del trattamento",
        text="Il trattamento è lecito ...",
        parent_key=None,
        ordinal=0,
    )
    doc = ParsedDocument(title="GDPR", sections=[sec])
    assert doc.sections[0].key == "art-6"


def test_chunk_context_defaults_to_none_and_scored_chunk_wraps_it():
    chunk = Chunk(
        id=uuid.uuid4(),
        section_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        corpus_id="gdpr",
        profile="plain",
        ordinal=0,
        heading="Art. 6",
        text="testo",
    )
    assert chunk.context is None
    scored = ScoredChunk(chunk=chunk, score=0.5)
    assert scored.chunk.text == "testo" and scored.score == 0.5


def test_build_sections_assigns_ids_and_resolves_parents():
    doc = document_id("gdpr", "file:x")
    parsed = ParsedDocument(
        title="T",
        sections=[
            ParsedSection(
                key="art-6",
                kind="article",
                label="Articolo 6",
                heading="H",
                text="",
                parent_key=None,
                ordinal=0,
            ),
            ParsedSection(
                key="art-6/par-1",
                kind="paragraph",
                label="1.",
                heading="",
                text="x",
                parent_key="art-6",
                ordinal=1,
            ),
        ],
    )
    first = build_sections(doc, parsed)
    assert [s.id for s in first] == [section_id(doc, "art-6"), section_id(doc, "art-6/par-1")]
    assert first[0].parent_id is None
    assert first[1].parent_id == first[0].id
    assert first[1].document_id == doc and first[1].text == "x"
    assert [s.id for s in build_sections(doc, parsed)] == [s.id for s in first]
