"""An eval killed mid-way resumes its runs without repeating the completed model calls.

Real ``kiwi`` subprocesses on a database of their own (see test_ingest_crash_recovery.py).
"""

import psycopg
import pytest
from tests.helpers import GDPR_ITEMS, kiwi

pytestmark = pytest.mark.integration

# CitingChat's agent loop takes two model turns per run (search, then answer).
TURNS_PER_RUN = 2


def test_eval_resumes_after_a_crash(env_with_indexed_gdpr, tmp_path):
    log, flag = tmp_path / "chat.log", tmp_path / "crash"
    flag.touch()
    env = {
        **env_with_indexed_gdpr,
        "KIWI_CHAT_FACTORY": "tests.fakes:crashing_chat_factory",
        "KIWI_TEST_CHAT_LOG": str(log),
        "KIWI_TEST_CRASH_FLAG": str(flag),
        "EVAL_CONCURRENCY": "1",
    }
    # A queue worker uses the stored queue config for its first poll, and the ingest left
    # the default concurrency there: store EVAL_CONCURRENCY=1 before the eval starts.
    stored = kiwi("runs", "recover", env=env)
    assert stored.returncode == 0, stored.stdout + stored.stderr

    args = ("eval", "run", f"file:{GDPR_ITEMS}", "--strategy", "agentic", "--name", "crash1")
    crashed = kiwi(*args, env=env)
    assert crashed.returncode == 1, crashed.stdout + crashed.stderr
    assert not flag.exists()  # died on the second complete_tools call

    recovered = kiwi("runs", "recover", env=env)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr

    with psycopg.connect(env["DATABASE_URL"]) as c:
        rows = c.execute(
            "SELECT question_id, ok FROM eval_results WHERE eval_id = 'crash1' ORDER BY 1"
        ).fetchall()
    assert rows == [("gdpr-001", True), ("gdpr-002", True)]
    # the turns of an uninterrupted eval, plus the one the crash interrupted
    assert len(log.read_text().splitlines()) == 2 * TURNS_PER_RUN + 1

    again = kiwi(*args, env=env)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "eval crash1: 2 runs, 0 failed; see kiwi eval report crash1" in again.stdout
