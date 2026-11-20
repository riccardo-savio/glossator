"""An eval killed mid-way resumes its runs without repeating the completed model calls.

Real ``glossa`` subprocesses on a database of their own (see test_ingest_crash_recovery.py).
"""

import json

import psycopg
import pytest
from tests.helpers import GDPR_ITEMS, glossa

pytestmark = pytest.mark.integration

# CitingChat's agent loop takes two model turns per run (search, then answer).
TURNS_PER_RUN = 2


def test_eval_resumes_after_a_crash(env_with_indexed_gdpr, tmp_path):
    log, flag = tmp_path / "chat.log", tmp_path / "crash"
    flag.touch()
    env = {
        **env_with_indexed_gdpr,
        "GLOSSA_CHAT_FACTORY": "tests.fakes:crashing_chat_factory",
        "GLOSSA_TEST_CHAT_LOG": str(log),
        "GLOSSA_TEST_CRASH_FLAG": str(flag),
        "EVAL_CONCURRENCY": "1",
        # Die on the first model turn of the second question: the first one has completed.
        "GLOSSA_TEST_CRASH_AT": str(TURNS_PER_RUN + 1),
    }
    # A queue worker uses the stored queue config for its first poll, and the ingest left
    # the default concurrency there: store EVAL_CONCURRENCY=1 before the eval starts.
    stored = glossa("runs", "recover", env=env)
    assert stored.returncode == 0, stored.stdout + stored.stderr

    args = ("eval", "run", f"file:{GDPR_ITEMS}", "--strategy", "agentic", "--name", "crash1")
    crashed = glossa(*args, env=env)
    assert crashed.returncode == 1, crashed.stdout + crashed.stderr
    assert not flag.exists()  # died on the first turn of gdpr-002
    assert len(log.read_text().splitlines()) == TURNS_PER_RUN + 1

    recovered = glossa("runs", "recover", env=env)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr

    with psycopg.connect(env["DATABASE_URL"]) as c:
        rows = c.execute(
            "SELECT question_id, ok FROM eval_results WHERE eval_id = 'crash1' ORDER BY 1"
        ).fetchall()
    assert rows == [("gdpr-001", True), ("gdpr-002", True)]
    # the turns of an uninterrupted eval plus the one the crash interrupted: gdpr-001,
    # completed before the crash, was not asked again
    assert len(log.read_text().splitlines()) == 2 * TURNS_PER_RUN + 1
    first = json.loads(
        glossa("runs", "show", "crash1:gdpr-001:agentic:plain", "--json", env=env).stdout
    )
    assert [s["name"] for s in first["steps"]].count("agent_turn_step") == TURNS_PER_RUN

    again = glossa(*args, env=env)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "eval crash1: 2 runs, 0 failed; see glossa eval report crash1" in again.stdout
