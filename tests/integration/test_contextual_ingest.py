import os
import subprocess
from pathlib import Path

import psycopg
import pytest
from tests.fakes import fake_env

from kiwi.db.migrate import migrate
from kiwi.domain import Corpus
from kiwi.store.repository import corpus_index_costs, index_counts, upsert_corpus
from kiwi.workflows.ingest import ingest_corpus_wf

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).parents[2]
GDPR_FILE_SOURCE = f"file:{REPO_ROOT / 'tests' / 'fixtures' / 'eurlex' / 'gdpr_excerpt.html'}"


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
    again = ingest_corpus_wf("gdpr", [gdpr_fixture_source], "contextual")[0]
    assert again.skipped and again.context_usage.calls == 0


def kiwi(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["uv", "run", "--no-sync", "kiwi", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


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
        "KIWI_CHAT_FACTORY": "tests.fakes:crashing_context_chat_factory",
        "CONTEXT_CONCURRENCY": "1",
        "KIWI_TEST_CRASH_FLAG": str(flag),
        "KIWI_TEST_CHAT_LOG": str(log),
        "PYTHONPATH": str(REPO_ROOT),
    }
    p = kiwi("ingest", "gdpr", GDPR_FILE_SOURCE, "--profile", "contextual", env=env)
    assert p.returncode != 0, p.stdout + p.stderr
    assert not flag.exists()
    p2 = kiwi("ingest", "--recover-only", env=env)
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
