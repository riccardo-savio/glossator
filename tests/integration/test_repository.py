import psycopg
import pytest

from glossator.chunking import chunk_sections
from glossator.domain import Corpus, SectionRef, document_id
from glossator.errors import NotFoundError
from glossator.inference.base import Usage
from glossator.parsing.references import extract_refs
from glossator.store.repository import (
    add_index_cost,
    chunks_missing_embedding,
    corpus_index_costs,
    corpus_profiles,
    get_corpus,
    index_counts,
    load_raw,
    load_sections,
    replace_chunks,
    replace_sections,
    save_document,
    set_embeddings,
    upsert_corpus,
)

pytestmark = pytest.mark.integration


def count(conn, table):
    return conn.execute(f"select count(*) from {table}").fetchone()[0]


@pytest.fixture
def doc(conn, gdpr_sections):
    upsert_corpus(conn, Corpus(id="gdpr", name="GDPR", language="it"))
    doc_id = gdpr_sections[0].document_id
    save_document(conn, doc_id, "gdpr", "file:x", "GDPR", "<html/>", "h")
    return doc_id


@pytest.fixture
def gdpr_refs(gdpr_sections):
    return [
        SectionRef(src_section_id=s.id, raw=r.raw, target_key=r.target_key, external=r.external)
        for s in gdpr_sections
        for r in extract_refs(s.text, s.key if s.key.startswith("art-") else None)
    ]


def test_corpus_roundtrip_and_not_found(conn):
    upsert_corpus(conn, Corpus(id="c", name="A", language="it"))
    upsert_corpus(conn, Corpus(id="c", name="B", language="en"))
    assert get_corpus(conn, "c") == Corpus(id="c", name="B", language="en")
    with pytest.raises(NotFoundError):
        get_corpus(conn, "missing")


def test_save_document_skips_unchanged_content(conn):
    upsert_corpus(conn, Corpus(id="c", name="C", language="it"))
    d = document_id("c", "s")
    assert save_document(conn, d, "c", "s", "T", "raw1", "h1") is True
    assert save_document(conn, d, "c", "s", "T", "raw1", "h1") is False
    assert save_document(conn, d, "c", "s", "T2", "raw2", "h2") is True
    assert load_raw(conn, d) == "raw2"
    assert conn.execute("select title from documents").fetchone()[0] == "T2"
    with pytest.raises(NotFoundError):
        load_raw(conn, document_id("c", "nope"))


def test_replace_sections_is_idempotent(conn, doc, gdpr_sections, gdpr_refs):
    for _ in range(2):
        replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    assert count(conn, "sections") == len(gdpr_sections)
    assert count(conn, "section_refs") == len(gdpr_refs)


def test_load_sections_preserves_document_order(conn, doc, gdpr_sections, gdpr_refs):
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    assert load_sections(conn, doc) == gdpr_sections


def test_refs_resolve_within_document_and_external_stays_null(conn, doc, gdpr_sections, gdpr_refs):
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    keys = {s.key for s in gdpr_sections}
    resolvable = [r for r in gdpr_refs if not r.external and r.target_key in keys]
    assert resolvable, "fixture should contain an internal resolvable reference"
    resolved = conn.execute(
        "select count(*) from section_refs where dst_section_id is not null"
    ).fetchone()[0]
    assert resolved == len(resolvable)
    mismatched = conn.execute(
        "select count(*) from section_refs r join sections d on d.id = r.dst_section_id "
        "where d.key <> r.target_key"
    ).fetchone()[0]
    assert mismatched == 0
    external_resolved = conn.execute(
        "select count(*) from section_refs where external and dst_section_id is not null"
    ).fetchone()[0]
    assert external_resolved == 0


def test_replace_sections_rolls_back_on_failure(conn, doc, gdpr_sections, gdpr_refs):
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    broken = [*gdpr_sections, gdpr_sections[0]]  # duplicate primary key
    with pytest.raises(psycopg.errors.UniqueViolation):
        replace_sections(conn, doc, broken, [])
    assert count(conn, "sections") == len(gdpr_sections)
    assert count(conn, "section_refs") == len(gdpr_refs)


def test_replace_chunks_embedding_flow(conn, doc, gdpr_sections, gdpr_refs):
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    chunks = chunk_sections(gdpr_sections, "gdpr", "GDPR", "plain")
    replace_chunks(conn, doc, "plain", chunks, "it")
    replace_chunks(conn, doc, "plain", chunks, "it")  # idempotent
    assert count(conn, "chunks") == len(chunks)
    row = conn.execute("select text_it, text_en, embedding from chunks limit 1").fetchone()
    assert row[0] and row[1] is None and row[2] is None

    missing = chunks_missing_embedding(conn, doc, "plain", limit=3)
    assert len(missing) == 3
    set_embeddings(conn, [(c.id, [1.0] + [0.0] * 7) for c in missing])
    assert count(conn, "chunks where embedding is not null") == 3
    rest = chunks_missing_embedding(conn, doc, "plain", limit=1000)
    assert len(rest) == len(chunks) - 3


def test_replace_chunks_english_uses_text_en(conn, doc, gdpr_sections, gdpr_refs):
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    chunks = chunk_sections(gdpr_sections, "gdpr", "GDPR", "plain")[:2]
    replace_chunks(conn, doc, "plain", chunks, "en")
    only_en = count(conn, "chunks where text_en is not null and text_it is null")
    assert only_en == 2


def test_replace_sections_cascades_to_chunks(conn, doc, gdpr_sections, gdpr_refs):
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    replace_chunks(conn, doc, "plain", chunk_sections(gdpr_sections, "gdpr", "GDPR", "plain"), "it")
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    assert count(conn, "chunks") == 0


def test_index_counts_track_whether_sections_match_current_content(conn, doc, gdpr_sections):
    assert not index_counts(conn, doc, "plain").up_to_date  # saved, never indexed
    replace_sections(conn, doc, gdpr_sections, [])
    counts = index_counts(conn, doc, "plain")
    assert counts.up_to_date and counts.sections == len(gdpr_sections)
    assert (counts.refs, counts.chunks, counts.missing_embeddings) == (0, 0, 0)
    save_document(conn, doc, "gdpr", "file:x", "GDPR", "<html>new</html>", "hnew")
    assert not index_counts(conn, doc, "plain").up_to_date


def test_replace_chunks_resets_costs_of_that_profile_only(conn, doc, gdpr_sections, gdpr_refs):
    replace_sections(conn, doc, gdpr_sections, gdpr_refs)
    chunks = chunk_sections(gdpr_sections, "gdpr", "GDPR", "plain")
    replace_chunks(conn, doc, "plain", chunks, "it")
    add_index_cost(conn, doc, "plain", "embed", Usage(10, 0, 1))
    add_index_cost(conn, doc, "alt", "embed", Usage(5, 0, 1))
    add_index_cost(conn, doc, "alt", "embed", Usage(5, 0, 1))
    replace_chunks(conn, doc, "plain", chunks, "it")
    assert corpus_index_costs(conn, "gdpr") == {"alt": {"embed": Usage(10, 0, 2)}}


def test_chunk_index_text_with_and_without_context(gdpr_sections):
    chunk = chunk_sections(gdpr_sections, "gdpr", "GDPR", "plain")[0]
    plain = chunk.model_copy(update={"context": None})
    assert plain.index_text() == chunk.heading + "\n" + chunk.text
    ctx = chunk.model_copy(update={"context": "ctx"})
    assert ctx.index_text() == chunk.heading + "\nctx\n" + chunk.text


def test_corpus_profiles_counts_chunks_per_profile(indexed_gdpr, conn):
    profiles = corpus_profiles(conn, "gdpr")
    assert list(profiles) == ["plain"] and profiles["plain"] > 0


def test_corpus_profiles_empty_corpus(empty_corpus_it, conn):
    assert corpus_profiles(conn, "vuoto") == {}


def test_corpus_chunks_in_order_follows_the_document(conn, two_corpora_indexed):
    from glossator.store.repository import corpus_chunks_in_order

    chunks = corpus_chunks_in_order(conn, "gdpr", "plain")
    assert chunks and {c.corpus_id for c in chunks} == {"gdpr"}
    assert {c.profile for c in chunks} == {"plain"}
    position = {
        sid: pos
        for sid, pos in conn.execute(
            "SELECT s.id, s.position FROM sections s JOIN documents d ON d.id = s.document_id"
            " WHERE d.corpus_id = 'gdpr'"
        ).fetchall()
    }
    order = [(position[c.section_id], c.ordinal) for c in chunks]
    assert order == sorted(order)  # reading order, then chunk ordinal within a section
    assert len({c.id for c in chunks}) == len(chunks)
    assert (
        len(chunks)
        == conn.execute(
            "SELECT count(*) FROM chunks WHERE corpus_id = 'gdpr' AND profile = 'plain'"
        ).fetchone()[0]
    )
    assert corpus_chunks_in_order(conn, "gdpr", "contextual") == []
