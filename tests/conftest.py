from pathlib import Path

import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

from kiwi.db.migrate import migrate

# Must match the image pinned in docker-compose.yml.
PARADEDB_IMAGE = "paradedb/paradedb:0.26.8-pg18"
TEST_EMBED_DIM = 8
FIXTURES = Path(__file__).parent / "fixtures" / "eurlex"
DOMAIN_TABLES = "section_refs, chunks, sections, documents, corpora"


@pytest.fixture(scope="session")
def pg_url():
    with PostgresContainer(PARADEDB_IMAGE, driver=None) as pg:
        url = pg.get_connection_url()
        with psycopg.connect(url, autocommit=True) as c:
            migrate(c, embed_dim=TEST_EMBED_DIM)
        yield url


@pytest.fixture
def conn(pg_url):
    with psycopg.connect(pg_url, autocommit=True) as c:
        c.execute(f"TRUNCATE {DOMAIN_TABLES} CASCADE")
        yield c


@pytest.fixture(scope="session")
def gdpr_sections():
    from kiwi.domain import build_sections, document_id
    from kiwi.parsing.eurlex import parse_eurlex

    html = (FIXTURES / "gdpr_excerpt.html").read_text()
    doc_id = document_id("gdpr", "file:tests/fixtures/eurlex/gdpr_excerpt.html")
    return build_sections(doc_id, parse_eurlex(html))


def _index_corpus(conn, corpus_id: str, sections, source: str, title: str = "GDPR"):
    """Insert corpus, document, sections, refs and embedded chunks (profile 'plain')."""
    from tests.fakes import HashEmbedder

    from kiwi.chunking import chunk_sections
    from kiwi.domain import Corpus, SectionRef, document_id, section_id
    from kiwi.parsing.references import extract_refs
    from kiwi.store.repository import (
        replace_chunks,
        replace_sections,
        save_document,
        set_embeddings,
        upsert_corpus,
    )

    doc_id = document_id(corpus_id, source)
    # re-key the shared fixture sections to this corpus's document
    mapping = {s.id: section_id(doc_id, s.key) for s in sections}
    local = [
        s.model_copy(
            update={
                "id": mapping[s.id],
                "document_id": doc_id,
                "parent_id": mapping[s.parent_id] if s.parent_id else None,
            }
        )
        for s in sections
    ]
    upsert_corpus(conn, Corpus(id=corpus_id, name=corpus_id, language="it"))
    save_document(conn, doc_id, corpus_id, source, title, "<html/>")
    refs = [
        SectionRef(src_section_id=s.id, raw=r.raw, target_key=r.target_key, external=r.external)
        for s in local
        for r in extract_refs(s.text, s.key if s.key.startswith("art-") else None)
    ]
    replace_sections(conn, doc_id, local, refs)
    chunks = chunk_sections(local, corpus_id, title, "plain")
    replace_chunks(conn, doc_id, "plain", chunks, "it")
    vectors, _ = HashEmbedder(TEST_EMBED_DIM).embed([c.heading + "\n" + c.text for c in chunks])
    set_embeddings(conn, [(c.id, v) for c, v in zip(chunks, vectors, strict=True)])
    return doc_id


@pytest.fixture
def indexed_gdpr(conn, gdpr_sections):
    """Corpus 'gdpr' (it) fully indexed: document, sections, refs, chunks with embeddings."""
    return _index_corpus(conn, "gdpr", gdpr_sections, "file:gdpr")


@pytest.fixture
def two_corpora_indexed(conn, gdpr_sections):
    """Corpora 'gdpr' and 'other' both indexed with identical content."""
    _index_corpus(conn, "gdpr", gdpr_sections, "file:gdpr")
    _index_corpus(conn, "other", gdpr_sections, "file:other")
