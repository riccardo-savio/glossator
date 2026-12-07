from uuid import uuid4

import pytest

from glossator.domain import chunk_id, document_id, section_id
from glossator.errors import NotFoundError
from glossator.store.sections import (
    ancestors,
    child_sections,
    corpus_has_references,
    get_section,
    outgoing_references,
    section_chunks,
    uncovered_references,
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


@pytest.fixture
def chunk_of(sid):
    return lambda key: str(chunk_id(sid(key), "plain", 0))


P1 = "GDPR — Articolo 6 (Liceità del trattamento), paragrafo 1"


def test_references_to_unretrieved_sections_are_uncovered(conn, indexed_gdpr, chunk_of):
    labels = uncovered_references(conn, [chunk_of("art-6/par-2")], limit=10)
    assert labels == [f"{P1}, lettera c)", f"{P1}, lettera e)"]


def test_reference_covered_by_retrieved_ancestor(conn, indexed_gdpr, chunk_of):
    retrieved = [chunk_of("art-6/par-2"), chunk_of("art-6/par-1")]
    assert uncovered_references(conn, retrieved, limit=10) == []


def test_reference_to_article_covered_by_retrieved_paragraph(conn, indexed_gdpr, sid, chunk_of):
    conn.execute(
        "INSERT INTO section_refs (src_section_id, raw, target_key, dst_section_id)"
        " VALUES (%s, 'articolo 5', 'art-5', %s)",
        (sid("art-6/par-4"), sid("art-5")),
    )
    alone = uncovered_references(conn, [chunk_of("art-6/par-4")], limit=10)
    assert "GDPR — Articolo 5 (Principi applicabili al trattamento di dati personali)" in alone
    covered = uncovered_references(conn, [chunk_of("art-6/par-4"), chunk_of("art-5/par-1")], 10)
    assert not any("Articolo 5" in label for label in covered)


def test_sibling_paragraph_is_not_coverage(conn, indexed_gdpr, chunk_of):
    only_par2 = uncovered_references(conn, [chunk_of("art-5/par-2")], 10)
    assert only_par2 == [
        "GDPR — Articolo 5 (Principi applicabili al trattamento di dati personali), paragrafo 1"
    ]


def test_unresolved_and_external_references_are_ignored(conn, indexed_gdpr, chunk_of):
    # art-2/par-3 cites article 98 (outside the excerpt) and an external regulation
    assert uncovered_references(conn, [chunk_of("art-2/par-3")], limit=10) == []


def test_limit_is_applied(conn, indexed_gdpr, chunk_of):
    assert len(uncovered_references(conn, [chunk_of("art-6/par-2")], limit=1)) == 1


def test_no_chunks_no_references(conn, indexed_gdpr):
    assert uncovered_references(conn, [], limit=10) == []
