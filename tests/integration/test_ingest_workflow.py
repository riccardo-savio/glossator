from pathlib import Path

import pytest

from kiwi.domain import Corpus
from kiwi.errors import NotFoundError
from kiwi.store.repository import upsert_corpus
from kiwi.workflows.ingest import ingest_corpus_wf, ingest_document_wf

AIACT_SOURCE = f"file:{Path(__file__).parents[1] / 'fixtures' / 'eurlex' / 'aiact_excerpt.html'}"

pytestmark = pytest.mark.integration


def count(conn, what):
    return conn.execute(f"select count(*) from {what}").fetchone()[0]


@pytest.fixture
def gdpr_corpus(conn):
    upsert_corpus(conn, Corpus(id="gdpr", name="GDPR", language="it"))


def test_ingest_document_end_to_end(dbos_runtime, conn, gdpr_corpus, gdpr_fixture_source):
    r = ingest_document_wf("gdpr", gdpr_fixture_source)
    assert r.chunks > 0 and r.refs > 0 and not r.skipped
    assert r.sections == count(conn, "sections")
    assert r.refs == count(conn, "section_refs")
    assert r.chunks == count(conn, "chunks where profile = 'plain'")
    assert count(conn, "chunks where embedding is null") == 0
    assert r.embed_usage.calls >= 1 and r.embed_usage.prompt_tokens > 0
    title, raw = conn.execute("select title, raw from documents").fetchone()
    assert "2016/679" in title and raw.lstrip().startswith("<")
    # chunk headings use the corpus' short name, not the long official title
    assert count(conn, "chunks where heading like 'GDPR%'") == r.chunks


def test_reingest_is_idempotent_and_skipped(dbos_runtime, conn, gdpr_corpus, gdpr_fixture_source):
    first = ingest_document_wf("gdpr", gdpr_fixture_source)
    second = ingest_document_wf("gdpr", gdpr_fixture_source)
    assert second.skipped and count(conn, "chunks") == first.chunks
    assert (second.sections, second.refs, second.chunks) == (
        first.sections,
        first.refs,
        first.chunks,
    )
    assert second.embed_usage.calls == 0


def test_reingest_embeds_only_missing_chunks(dbos_runtime, conn, gdpr_corpus, gdpr_fixture_source):
    first = ingest_document_wf("gdpr", gdpr_fixture_source)
    conn.execute("update chunks set embedding = null where id in (select id from chunks limit 3)")
    second = ingest_document_wf("gdpr", gdpr_fixture_source)
    assert not second.skipped and second.chunks == first.chunks
    assert 0 < second.embed_usage.prompt_tokens < first.embed_usage.prompt_tokens
    assert count(conn, "chunks where embedding is null") == 0


def test_ingest_corpus_runs_every_source(dbos_runtime, conn, gdpr_corpus, gdpr_fixture_source):
    sources = [gdpr_fixture_source, AIACT_SOURCE]
    reports = ingest_corpus_wf("gdpr", sources)
    assert len(reports) == 2 and len({r.document_id for r in reports}) == 2
    assert all(r.chunks > 0 and not r.skipped for r in reports)
    assert count(conn, "documents") == 2
    assert count(conn, "chunks") == sum(r.chunks for r in reports)
    assert count(conn, "chunks where embedding is null") == 0


def test_ingest_unknown_corpus_raises(dbos_runtime, conn, gdpr_fixture_source):
    with pytest.raises(NotFoundError):
        ingest_document_wf("missing", gdpr_fixture_source)
