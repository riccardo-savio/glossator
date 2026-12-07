import uuid
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
import pytest
from psycopg import sql
from testcontainers.community.postgres import PostgresContainer

from glossator.db.migrate import migrate

# Must match the image pinned in docker-compose.yml.
PARADEDB_IMAGE = "paradedb/paradedb:0.26.8-pg18"
TEST_EMBED_DIM = 8
FIXTURES = Path(__file__).parent / "fixtures" / "eurlex"
DOMAIN_TABLES = "eval_runs, section_refs, chunks, sections, documents, corpora"


@pytest.fixture(scope="session")
def pg_url():
    with PostgresContainer(PARADEDB_IMAGE, driver=None) as pg:
        url = pg.get_connection_url()
        with psycopg.connect(url, autocommit=True) as c:
            migrate(c, embed_dim=TEST_EMBED_DIM)
        yield url


@pytest.fixture
def make_database(pg_url):
    """Factory: create an empty database on the test container and return its URL.

    For tests that need their own DBOS system tables (e.g. subprocesses recovering
    workflows), isolated from the in-process ``dbos_runtime``. Dropped at teardown.
    """
    created: list[str] = []

    def make() -> str:
        name = f"glossator_{uuid.uuid4().hex[:12]}"
        with psycopg.connect(pg_url, autocommit=True) as c:
            c.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        created.append(name)
        return urlsplit(pg_url)._replace(path=f"/{name}").geturl()

    yield make
    with psycopg.connect(pg_url, autocommit=True) as c:
        for name in created:
            c.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture(scope="session")
def span_exporter():
    """In-memory exporter on the process-wide tracer provider (installed once)."""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from glossator.telemetry import setup_tracing

    exporter = InMemorySpanExporter()
    assert setup_tracing(exporter=exporter)
    return exporter


@pytest.fixture(scope="session")
def dbos_runtime(pg_url, span_exporter, tmp_path_factory):
    """DBOS launched in-process on the test database, with the inference fakes.

    The settings are built from ``fake_env`` without leaking it into ``os.environ``.
    """
    from tests.fakes import fake_env

    from glossator.config import Settings
    from glossator.workflows.runtime import init_dbos, shutdown_dbos

    with pytest.MonkeyPatch.context() as mp:
        for key, value in fake_env(pg_url).items():
            mp.setenv(key, value)
        mp.setenv("GLOSSATOR_DATA_DIR", str(tmp_path_factory.mktemp("glossator-data")))
        settings = Settings(_env_file=None)
    init_dbos(settings)
    yield settings
    shutdown_dbos()


@pytest.fixture
def data_dir(dbos_runtime) -> Path:
    """The session's temporary GLOSSATOR_DATA_DIR."""
    return dbos_runtime.data_dir


@pytest.fixture(scope="session")
def gdpr_fixture_source() -> str:
    return f"file:{FIXTURES / 'gdpr_excerpt.html'}"


@pytest.fixture
def conn(pg_url):
    with psycopg.connect(pg_url, autocommit=True) as c:
        c.execute(f"TRUNCATE {DOMAIN_TABLES} CASCADE")
        yield c


@pytest.fixture(scope="session")
def gdpr_sections():
    from glossator.domain import build_sections, document_id
    from glossator.parsing.eurlex import parse_eurlex

    html = (FIXTURES / "gdpr_excerpt.html").read_text()
    doc_id = document_id("gdpr", "file:tests/fixtures/eurlex/gdpr_excerpt.html")
    return build_sections(doc_id, parse_eurlex(html))


def _index_corpus(conn, corpus_id: str, sections, source: str, title: str = "GDPR"):
    """Insert corpus, document, sections, refs and embedded chunks (profile 'plain')."""
    from tests.fakes import HashEmbedder

    from glossator.chunking import chunk_sections
    from glossator.domain import Corpus, SectionRef, document_id, section_id
    from glossator.parsing.references import extract_refs
    from glossator.store.repository import (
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
    save_document(conn, doc_id, corpus_id, source, title, "<html/>", "h")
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


@pytest.fixture
def scripted_chat():
    """A ``ScriptedChat`` served by ``fake_chat_factory`` for the duration of one test."""
    from tests.fakes import ScriptedChat, set_chat_override

    chat = ScriptedChat()
    set_chat_override(chat)
    yield chat
    set_chat_override(None)


@pytest.fixture
def scripted_router():
    """A ``ScriptedRouter`` served by ``fake_router_factory`` for the duration of one test."""
    from tests.fakes import ScriptedRouter, set_router_override

    router = ScriptedRouter()
    set_router_override(router)
    yield router
    set_router_override(None)


@pytest.fixture
def empty_corpus_it(conn):
    from glossator.domain import Corpus
    from glossator.store.repository import upsert_corpus

    upsert_corpus(conn, Corpus(id="vuoto", name="Vuoto", language="it"))


@pytest.fixture
def env_with_indexed_gdpr(make_database):
    """Environment for ``glossator`` subprocesses on a database of their own, with 'gdpr' ingested.

    The in-process ``dbos_runtime`` never sees that database, so it cannot race the
    subprocesses to recover their workflows.
    """
    import os

    from tests.fakes import fake_env
    from tests.helpers import GDPR_FILE_SOURCE, REPO_ROOT, glossator

    from glossator.domain import Corpus
    from glossator.store.repository import upsert_corpus

    url = make_database()
    with psycopg.connect(url, autocommit=True) as c:
        migrate(c, embed_dim=TEST_EMBED_DIM)
        upsert_corpus(c, Corpus(id="gdpr", name="GDPR", language="it"))
    env = {**os.environ, **fake_env(url), "PYTHONPATH": str(REPO_ROOT)}
    p = glossator("ingest", "gdpr", GDPR_FILE_SOURCE, env=env)
    assert p.returncode == 0, p.stdout + p.stderr
    return env
