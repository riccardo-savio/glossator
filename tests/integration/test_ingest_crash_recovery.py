"""A process killed mid-ingestion is resumed by the next one from its last completed step.

Both runs are real ``kiwi`` subprocesses on a database of their own: the in-process
``dbos_runtime`` (another DBOS executor named "local", same application version) never
sees these workflows, so it cannot race to recover them.
"""

import os
import subprocess
import time
from pathlib import Path

import psycopg
import pytest
from tests.fakes import fake_env

from kiwi.db.migrate import migrate
from kiwi.domain import Corpus
from kiwi.store.repository import upsert_corpus

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).parents[2]
GDPR_FILE_SOURCE = f"file:{REPO_ROOT / 'tests' / 'fixtures' / 'eurlex' / 'gdpr_excerpt.html'}"


def kiwi(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["uv", "run", "--no-sync", "kiwi", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def step_runs(conn, step: str) -> list[int]:
    """Completion times (epoch ms) of the checkpoints of ``step`` in DBOS's step table."""
    rows = conn.execute(
        "select completed_at_epoch_ms from dbos.operation_outputs where function_name = %s",
        (step,),
    ).fetchall()
    return [r[0] for r in rows]


def test_resume_after_crash_does_not_redo_parse(make_database, tmp_path):
    url = make_database()
    with psycopg.connect(url, autocommit=True) as c:
        migrate(c, embed_dim=8)
        upsert_corpus(c, Corpus(id="gdpr", name="GDPR", language="it"))
    flag = tmp_path / "crash"
    flag.touch()
    env = {
        **os.environ,
        **fake_env(url),
        "KIWI_EMBEDDER_FACTORY": "tests.fakes:crashing_embedder_factory",
        "KIWI_TEST_CRASH_FLAG": str(flag),
        "PYTHONPATH": str(REPO_ROOT),  # `tests.fakes` importable outside pytest
    }

    p = kiwi("ingest", "gdpr", GDPR_FILE_SOURCE, env=env)
    assert p.returncode == 1, p.stdout + p.stderr
    assert not flag.exists()  # crashed inside the first embed call
    restarted_at_ms = time.time() * 1000

    # restarting DBOS recovers the pending workflow
    p2 = kiwi("ingest", "--recover-only", env=env)
    assert p2.returncode == 0, p2.stdout + p2.stderr

    with psycopg.connect(url) as c:
        statuses = c.execute("select name, status from dbos.workflow_status").fetchall()
        assert sorted(statuses) == [
            ("ingest_corpus_wf", "SUCCESS"),
            ("ingest_document_wf", "SUCCESS"),
        ]
        # parse ran once, in the crashed process; embed ran after the restart
        parse_runs = step_runs(c, "parse_step")
        assert len(parse_runs) == 1 and parse_runs[0] < restarted_at_ms
        embed_runs = step_runs(c, "embed_step")
        assert len(embed_runs) == 1 and embed_runs[0] > restarted_at_ms
        # a re-run of parse_step would have cascade-deleted the replayed chunks
        chunks = c.execute("select count(*) from chunks").fetchone()[0]
        missing = c.execute("select count(*) from chunks where embedding is null").fetchone()[0]
        assert chunks > 0 and missing == 0
