"""An agent run killed mid-way is resumed without repeating the completed model calls.

Real ``kiwi`` subprocesses on a database of their own (see test_ingest_crash_recovery.py).
"""

import json
import os
import subprocess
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


@pytest.fixture
def env_with_indexed_gdpr(make_database):
    url = make_database()
    with psycopg.connect(url, autocommit=True) as c:
        migrate(c, embed_dim=8)
        upsert_corpus(c, Corpus(id="gdpr", name="GDPR", language="it"))
    env = {**os.environ, **fake_env(url), "PYTHONPATH": str(REPO_ROOT)}
    p = kiwi("ingest", "gdpr", GDPR_FILE_SOURCE, env=env)
    assert p.returncode == 0, p.stdout + p.stderr
    return env


def test_agent_resumes_without_repeating_llm_calls(env_with_indexed_gdpr, tmp_path):
    log, flag = tmp_path / "chat.log", tmp_path / "crash"
    flag.touch()
    env = {
        **env_with_indexed_gdpr,
        "KIWI_CHAT_FACTORY": "tests.fakes:crashing_chat_factory",
        "KIWI_TEST_CHAT_LOG": str(log),
        "KIWI_TEST_CRASH_FLAG": str(flag),
    }
    crashed = kiwi("ask", "gdpr", "consenso", "--strategy", "agentic", env=env)
    assert crashed.returncode == 1, crashed.stdout + crashed.stderr
    assert not flag.exists()

    listed = kiwi("runs", "list", "--json", env=env)
    run_id = json.loads(listed.stdout)[0]["run_id"]
    pending = json.loads(kiwi("runs", "show", run_id, "--json", env=env).stdout)
    assert pending["status"] == "PENDING"  # show does not resume the run

    recovered = kiwi("runs", "recover", env=env)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    done = json.loads(kiwi("runs", "show", run_id, "--json", env=env).stdout)
    assert done["status"] == "SUCCESS" and done["result"]["citations"]
    assert len(log.read_text().splitlines()) == 3  # turn 1 not repeated: 2 + 1, not 4
    assert [s["name"] for s in done["steps"]].count("agent_turn_step") == 2
