"""End-to-end smoke test: the real ``glossator`` entry point as a subprocess, on its own database.

A subprocess keeps the CLI's DBOS singleton apart from the session ``dbos_runtime``.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
from tests.fakes import fake_env

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).parents[2]
GDPR_FILE_SOURCE = f"file:{REPO_ROOT / 'tests' / 'fixtures' / 'eurlex' / 'gdpr_excerpt.html'}"


@pytest.fixture
def cli_env(make_database):
    return {
        **os.environ,
        **fake_env(make_database()),
        "PYTHONPATH": str(REPO_ROOT),  # `tests.fakes` importable outside pytest
    }


def run(args, env, check=True):
    # Run from an empty directory: Settings reads `.env` from the cwd, and a developer's
    # real `.env` in the repo root must not leak into these tests.
    with tempfile.TemporaryDirectory() as empty_cwd:
        r = subprocess.run(
            ["uv", "run", "--project", str(REPO_ROOT), "--no-sync", "glossator", *args],
            cwd=empty_cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


def test_cli_end_to_end(cli_env):
    run(["db", "init"], cli_env)
    run(["corpus", "create", "gdpr", "--name", "GDPR", "--lang", "it"], cli_env)
    ingest = run(["ingest", "gdpr", GDPR_FILE_SOURCE], cli_env)
    assert "chunks" in ingest.stdout

    out = run(["ask", "gdpr", "Quando il trattamento è lecito?", "--json"], cli_env)
    data = json.loads(out.stdout)  # nothing but the JSON on stdout
    assert data["citations"] and data["usage"]["calls"] == 2

    assert data["route"]["route"] == "answer"  # auto is the default strategy

    human = run(["ask", "gdpr", "Quando il trattamento è lecito?"], cli_env)
    assert human.stdout.startswith("route: answer — fake\n\n")
    assert "1. " in human.stdout and "tokens:" in human.stdout and "calls: 2" in human.stdout
    print(human.stdout)


def test_cli_agentic_ask_and_runs(cli_env):
    run(["db", "init"], cli_env)
    run(["corpus", "create", "gdpr", "--name", "GDPR", "--lang", "it"], cli_env)
    run(["ingest", "gdpr", GDPR_FILE_SOURCE], cli_env)
    r = run(["ask", "gdpr", "Quando il trattamento è lecito?", "--strategy", "agentic"], cli_env)
    assert "search" in r.stderr and "run: " in r.stdout
    assert r.stderr.startswith("run ")
    runs = json.loads(run(["runs", "list", "--json"], cli_env).stdout)
    assert runs[0]["strategy"] == "agentic" and runs[0]["status"] == "SUCCESS"
    listing = run(["runs", "list"], cli_env).stdout
    assert runs[0]["run_id"] in listing and "agentic" in listing
    shown = run(["runs", "show", runs[0]["run_id"]], cli_env).stdout
    assert "model → search(" in shown and "answer with" not in shown  # no generate_step


def test_cli_runs_show_unknown_is_clean_error(cli_env):
    run(["db", "init"], cli_env)
    r = run(["runs", "show", "nope"], cli_env, check=False)
    assert r.returncode == 2 and "nope" in r.stderr and "Traceback" not in r.stderr


def test_cli_runs_recover_with_nothing_pending(cli_env):
    run(["db", "init"], cli_env)
    r = run(["runs", "recover"], cli_env)
    assert "0 completed" in r.stdout and "0 failed" in r.stdout


def test_cli_unknown_corpus_is_clean_error(cli_env):
    run(["db", "init"], cli_env)
    r = run(["ask", "nope", "x"], cli_env, check=False)
    assert r.returncode == 2 and "nope" in r.stderr and "Traceback" not in r.stderr
    assert json.loads(run(["runs", "list", "--json"], cli_env).stdout) == []  # no run created


def test_cli_ask_before_db_init_is_clean_error(cli_env):
    r = run(["ask", "gdpr", "x"], cli_env, check=False)
    assert r.returncode == 2 and "glossator db init" in r.stderr and "Traceback" not in r.stderr


def test_cli_unreachable_database_is_clean_error(cli_env):
    env = {**cli_env, "DATABASE_URL": "postgresql://glossator:glossator@127.0.0.1:1/glossator"}
    r = run(["db", "init"], env, check=False)
    assert r.returncode == 1 and r.stderr.strip() and "Traceback" not in r.stderr


def test_cli_recover_only_with_nothing_pending(cli_env):
    run(["db", "init"], cli_env)
    r = run(["ingest", "--recover-only"], cli_env)
    assert "0 completed" in r.stdout and "0 failed" in r.stdout


def test_cli_embedding_endpoint_error_is_clean(cli_env):
    env = {**cli_env, "GLOSSATOR_EMBEDDER_FACTORY": "tests.fakes:unauthorized_embedder_factory"}
    run(["db", "init"], env)
    run(["corpus", "create", "gdpr", "--name", "GDPR", "--lang", "it"], env)
    r = run(["ingest", "gdpr", GDPR_FILE_SOURCE], env, check=False)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "401" in r.stderr and "Traceback" not in r.stderr


def test_cli_empty_question_is_clean_error(cli_env):
    run(["db", "init"], cli_env)
    r = run(["ask", "gdpr", ""], cli_env, check=False)
    assert r.returncode == 2 and "question" in r.stderr and "Traceback" not in r.stderr


def test_cli_missing_env_is_clean_error(cli_env):
    env = {k: v for k, v in cli_env.items() if k != "LLM_MODEL"}
    r = run(["db", "init"], env, check=False)
    assert r.returncode == 2 and "Traceback" not in r.stderr


def test_cli_eval_draft_writes_jsonl(cli_env, tmp_path):
    run(["db", "init"], cli_env)
    run(["corpus", "create", "gdpr", "--name", "GDPR", "--lang", "it"], cli_env)
    run(["ingest", "gdpr", GDPR_FILE_SOURCE], cli_env)
    out = tmp_path / "sub" / "draft.jsonl"
    r = run(["eval", "draft", "gdpr", "--n", "2", "--out", str(out)], cli_env)
    assert f"wrote 2 draft questions to {out}: review each one" in r.stdout
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [i["id"] for i in lines] == ["gdpr-000", "gdpr-001"]
