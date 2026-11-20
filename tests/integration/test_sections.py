from uuid import uuid4

import pytest

from glossa.domain import document_id, section_id
from glossa.errors import NotFoundError
from glossa.store.sections import (
    ancestors,
    child_sections,
    corpus_has_references,
    get_section,
    outgoing_references,
    section_chunks,
)


@pytest.fixture
def sid(indexed_gdpr):
    return lambda key: section_id(indexed_gdpr, key)


def test_section_chunks_cover_subtree(conn, indexed_gdpr, sid):
    chunks = section_chunks(conn, sid("art-6"), "plain")
    assert {c.section_id for c in chunks} >= {sid("art-6/par-1"), sid("art-6/par-4")}


def test_get_section_rejects_other_corpus(conn, two_corpora_indexed):
    other_art6 = section_id(document_id("other", "file:other"), "art-6")
    with pytest.raises(NotFoundError):
        get_section(conn, "gdpr", other_art6)


def test_get_section_found(conn, indexed_gdpr, sid):
    assert get_section(conn, "gdpr", sid("art-6")).key == "art-6"


def test_ancestors_and_children(conn, indexed_gdpr, sid):
    chain = [s.key for s in ancestors(conn, sid("art-6/par-1/pt-a"))]
    assert chain[:2] == ["art-6/par-1", "art-6"]
    kids = child_sections(conn, sid("art-6"))
    assert kids and all(k.parent_id == sid("art-6") for k in kids)


def test_outgoing_references_resolved_and_deduplicated(conn, indexed_gdpr, sid):
    refs = outgoing_references(conn, sid("art-6"))
    targets = [r.target.key for r in refs]
    assert targets and len(targets) == len(set(targets))


def test_corpus_has_references(conn, indexed_gdpr):
    assert corpus_has_references(conn, "gdpr")
    assert not corpus_has_references(conn, "nope")


def test_unknown_section(conn, indexed_gdpr):
    with pytest.raises(NotFoundError):
        get_section(conn, "gdpr", uuid4())
