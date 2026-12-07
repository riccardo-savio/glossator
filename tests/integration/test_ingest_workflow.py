from pathlib import Path

import pytest

from glossator.domain import Corpus
from glossator.errors import NotFoundError
from glossator.store.repository import corpus_index_costs, upsert_corpus
from glossator.workflows import ingest as ingest_module
from glossator.workflows.ingest import ingest_corpus_wf, ingest_document_wf

FIXTURES = Path(__file__).parents[1] / "fixtures" / "eurlex"
AIACT_SOURCE = f"file:{FIXTURES / 'aiact_excerpt.html'}"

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


def test_reingest_after_failed_parse_rebuilds_index(
    dbos_runtime, conn, gdpr_corpus, tmp_path, monkeypatch
):
    path = tmp_path / "gdpr.html"
    html = (FIXTURES / "gdpr_excerpt.html").read_text()
    path.write_text(html)
    source = f"file:{path}"
    ingest_document_wf("gdpr", source)

    # new content is fetched and saved, then parsing fails before the index is rebuilt
    path.write_text(html.replace("Liceità del trattamento", "Liceità zibaldone"))

    def broken_replace_sections(*args, **kwargs):
        raise RuntimeError("parse failed")

    with monkeypatch.context() as m:
        m.setattr(ingest_module, "replace_sections", broken_replace_sections)
        with pytest.raises(RuntimeError, match="parse failed"):
            ingest_document_wf("gdpr", source)
    assert count(conn, "chunks where text like '%zibaldone%' or heading like '%zibaldone%'") == 0

    # the content is unchanged since the failed run, but the index is stale: rebuild it
    r = ingest_document_wf("gdpr", source)
    assert not r.skipped and r.embed_usage.calls >= 1
    assert count(conn, "chunks where heading like '%zibaldone%'") >= 1
    assert count(conn, "chunks where embedding is null") == 0
    assert ingest_document_wf("gdpr", source).skipped


def test_reingest_skipped_when_only_monitoring_script_changes(
    dbos_runtime, conn, gdpr_corpus, tmp_path
):
    html = (FIXTURES / "gdpr_excerpt.html").read_text()
    script = '<script data-dtconfig="agentId={}|rpid={}"></script>'
    path = tmp_path / "gdpr.html"
    path.write_text(html.replace("<body", script.format("AAA", "1") + "<body", 1))
    source = f"file:{path}"
    first = ingest_document_wf("gdpr", source)
    assert not first.skipped and first.embed_usage.calls >= 1

    path.write_text(html.replace("<body", script.format("BBB", "2") + "<body", 1))
    second = ingest_document_wf("gdpr", source)
    assert second.skipped and second.embed_usage.calls == 0
    assert count(conn, "chunks") == first.chunks


def test_second_profile_keeps_first_profile_chunks(dbos_runtime, conn, gdpr_fixture_source):
    upsert_corpus(conn, Corpus(id="gdpr", name="GDPR", language="it"))
    ingest_corpus_wf("gdpr", [gdpr_fixture_source], "plain")
    q = "select count(*) from chunks where profile='plain' and embedding is not null"
    before = conn.execute(q).fetchone()[0]
    report = ingest_corpus_wf("gdpr", [gdpr_fixture_source], "alt")[0]
    after = conn.execute(q).fetchone()[0]
    assert before == after > 0
    assert report.chunks == before and not report.skipped


def test_index_costs_follow_embedding_usage(dbos_runtime, conn, gdpr_fixture_source):
    upsert_corpus(conn, Corpus(id="gdpr", name="GDPR", language="it"))
    report = ingest_corpus_wf("gdpr", [gdpr_fixture_source], "plain")[0]
    costs = corpus_index_costs(conn, "gdpr")
    assert costs["plain"]["embed"].prompt_tokens == report.embed_usage.prompt_tokens > 0
    ingest_corpus_wf("gdpr", [gdpr_fixture_source], "plain")  # unchanged: skipped
    assert corpus_index_costs(conn, "gdpr") == costs
