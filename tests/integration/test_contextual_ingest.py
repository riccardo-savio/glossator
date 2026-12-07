import os

import psycopg
import pytest
from tests.fakes import fake_env
from tests.helpers import GDPR_FILE_SOURCE, REPO_ROOT, glossator

from glossator.db.migrate import migrate
from glossator.domain import Corpus
from glossator.store.repository import corpus_index_costs, index_counts, upsert_corpus
from glossator.workflows.ingest import ingest_corpus_wf

pytestmark = pytest.mark.integration


def test_contextual_profile_indexes_context(dbos_runtime, conn, gdpr_fixture_source):
    upsert_corpus(conn, Corpus(id="gdpr", name="GDPR", language="it"))
    report = ingest_corpus_wf("gdpr", [gdpr_fixture_source], "contextual")[0]
    rows = conn.execute(
        "select context, text_it, embedding is null from chunks where profile='contextual'"
    ).fetchall()
    assert rows and all(c == "fake context" and "fake context" in t and not n for c, t, n in rows)
    assert report.context_usage.calls == report.chunks
    assert corpus_index_costs(conn, "gdpr")["contextual"]["context"].calls == report.chunks
    doc_id = conn.execute("select id from documents").fetchone()[0]
    counts = index_counts(conn, doc_id, "contextual")
    assert counts.missing_contexts == 0 and counts.missing_embeddings == 0
    # the plain profile of the same document never gets contexts
    again = ingest_corpus_wf("gdpr", [gdpr_fixture_source])[0]
    assert again.context_usage.calls == 0
    plain = conn.execute("select context from chunks where profile='plain'").fetchall()
    assert plain and all(c is None for (c,) in plain)
    again = ingest_corpus_wf("gdpr", [gdpr_fixture_source], "contextual")[0]
    assert again.skipped and again.context_usage.calls == 0


def test_unusable_context_output_indexes_the_chunk_without_context(
    dbos_runtime, conn, gdpr_fixture_source, monkeypatch
):
    from glossator.errors import LLMOutputError
    from glossator.inference.base import Usage
    from glossator.workflows import ingest

    real = ingest.contextualize_chunk
    bad: list[str] = []

    def flaky(chat, window, chunk, language):
        if not bad:
            bad.append(chunk.heading)
            raise LLMOutputError(
                "not JSON", usage=Usage(prompt_tokens=7, completion_tokens=3, calls=2)
            )
        return real(chat, window, chunk, language)

    monkeypatch.setattr(ingest, "contextualize_chunk", flaky)
    upsert_corpus(conn, Corpus(id="gdpr", name="GDPR", language="it"))
    report = ingest_corpus_wf("gdpr", [gdpr_fixture_source], "contextual")[0]
    assert report.chunks > 1
    empty = conn.execute(
        "select count(*) from chunks where profile='contextual' and context = ''"
    ).fetchone()[0]
    assert empty == 1
    doc_id = conn.execute("select id from documents").fetchone()[0]
    counts = index_counts(conn, doc_id, "contextual")
    assert counts.missing_contexts == 0 and counts.missing_embeddings == 0
    # the failed attempts are paid for: the chunk's 2 calls and the others' 1 each
    assert report.context_usage.calls == report.chunks + 1
    assert report.context_usage.prompt_tokens >= 7


def test_contextual_crash_resumes(make_database, tmp_path):
    url = make_database()
    with psycopg.connect(url, autocommit=True) as c:
        migrate(c, embed_dim=8)
        upsert_corpus(c, Corpus(id="gdpr", name="GDPR", language="it"))
    flag, log = tmp_path / "crash", tmp_path / "chat.log"
    flag.touch()
    env = {
        **os.environ,
        **fake_env(url),
        "GLOSSATOR_CHAT_FACTORY": "tests.fakes:crashing_context_chat_factory",
        "CONTEXT_CONCURRENCY": "1",
        "GLOSSATOR_TEST_CRASH_FLAG": str(flag),
        "GLOSSATOR_TEST_CHAT_LOG": str(log),
        "PYTHONPATH": str(REPO_ROOT),
    }
    p = glossator("ingest", "gdpr", GDPR_FILE_SOURCE, "--profile", "contextual", env=env)
    assert p.returncode != 0, p.stdout + p.stderr
    assert not flag.exists()
    p2 = glossator("ingest", "--recover-only", env=env)
    assert p2.returncode == 0, p2.stdout + p2.stderr

    with psycopg.connect(url) as c:
        n = c.execute("select count(*) from chunks where profile='contextual'").fetchone()[0]
        bad = c.execute(
            "select count(*) from chunks where context is null or embedding is null"
        ).fetchone()[0]
        calls = c.execute(
            "select calls from index_costs where profile='contextual' and kind='context'"
        ).fetchone()[0]
    assert n > 3 and bad == 0
    assert n + 1 <= len(log.read_text().splitlines()) <= n + 2
    assert calls == n
