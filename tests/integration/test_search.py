import pytest
from tests.fakes import HashEmbedder

from glossator.store.search import dense_search, keyword_search

pytestmark = pytest.mark.integration


def test_keyword_search_uses_italian_stemming(conn, indexed_gdpr):
    # query an inflected form; a hit must contain another inflection and not the query form
    hits = keyword_search(conn, "gdpr", "plain", "trattamenti", "it", k=20)
    assert any(
        "trattamento" in h.chunk.text.lower() and "trattamenti" not in h.chunk.text.lower()
        for h in hits
    )
    assert all(h.score > 0 for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_keyword_search_returns_full_chunks(conn, indexed_gdpr):
    hits = keyword_search(conn, "gdpr", "plain", "dati personali", "it", k=3)
    assert 0 < len(hits) <= 3
    assert all(h.chunk.heading and h.chunk.text and h.chunk.profile == "plain" for h in hits)


def test_keyword_search_query_syntax_is_inert(conn, indexed_gdpr):
    for q in ['"trattamento', "a:b (c", "dati AND (", "'; drop table chunks; --", "***"]:
        keyword_search(conn, "gdpr", "plain", q, "it", k=5)
    # field-qualified syntax is treated as plain words, not as a field query
    hits = keyword_search(conn, "gdpr", "plain", 'text_en:"dati personali"', "it", k=5)
    assert isinstance(hits, list)
    assert conn.execute("select count(*) from chunks").fetchone()[0] > 0


def test_keyword_search_scoped_and_k(conn, two_corpora_indexed):
    hits = keyword_search(conn, "gdpr", "plain", "trattamento", "it", k=50)
    assert hits and all(h.chunk.corpus_id == "gdpr" for h in hits)
    assert keyword_search(conn, "gdpr", "other-profile", "trattamento", "it", k=5) == []
    assert keyword_search(conn, "gdpr", "plain", "trattamento", "it", k=0) == []
    assert keyword_search(conn, "gdpr", "plain", "trattamento", "en", k=5) == []


def test_dense_search_scoped_to_corpus_and_profile(conn, two_corpora_indexed):
    vec = HashEmbedder(8).embed(["consenso"])[0][0]
    hits = dense_search(conn, "gdpr", "plain", vec, k=5)
    assert hits and all(h.chunk.corpus_id == "gdpr" and h.chunk.profile == "plain" for h in hits)
    assert dense_search(conn, "gdpr", "other-profile", vec, k=5) == []
    assert dense_search(conn, "gdpr", "plain", vec, k=0) == []


def test_dense_search_orders_by_cosine_and_skips_null(conn, indexed_gdpr):
    target = conn.execute("select heading, text from chunks limit 1").fetchone()
    vec = HashEmbedder(8).embed([target[0] + "\n" + target[1]])[0][0]
    hits = dense_search(conn, "gdpr", "plain", vec, k=5)
    assert hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    conn.execute("update chunks set embedding = null")
    assert dense_search(conn, "gdpr", "plain", vec, k=5) == []


def test_keyword_search_multi_term_filtered_on_multi_segment_index(conn, gdpr_sections):
    from tests.conftest import _index_corpus

    # Every commit writes its own immutable segment instead of buffering rows in the
    # mutable segment, so the BM25 index ends up with several segments.
    conn.execute("set paradedb.global_mutable_segment_rows = 0")
    for corpus in ("gdpr", "other"):
        for n in range(2):
            _index_corpus(conn, corpus, gdpr_sections, f"file:{corpus}-{n}")
    segments = conn.execute("select count(*) from pdb.index_segments('chunks_bm25')").fetchone()[0]
    assert segments >= 2
    # fresh statistics make the planner pick the parallel BM25 scan with a bitmap
    # intersection on chunks_corpus_profile_idx, the plan that used to fail
    conn.execute("analyze chunks")

    hits = keyword_search(conn, "gdpr", "plain", "basi giuridiche trattamento", "it", k=20)
    assert hits and all(h.chunk.corpus_id == "gdpr" for h in hits)
