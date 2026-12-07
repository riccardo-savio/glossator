"""``glossator eval run`` checks that fail before any run exists, and the ``ask`` profile option.

Real ``glossator`` subprocesses on a database of their own (see ``env_with_indexed_gdpr``).
"""

import json

import psycopg
import pytest
from tests.helpers import GDPR_ITEMS, glossator

pytestmark = pytest.mark.integration


def eval_run(env, *extra, items=GDPR_ITEMS):
    return glossator("eval", "run", f"file:{items}", "--strategy", "dense", *extra, env=env)


def test_eval_refuses_a_partly_indexed_profile(env_with_indexed_gdpr):
    env = env_with_indexed_gdpr
    with psycopg.connect(env["DATABASE_URL"], autocommit=True) as c:
        c.execute("UPDATE chunks SET embedding = NULL WHERE id = (SELECT id FROM chunks LIMIT 1)")
    p = eval_run(env, "--name", "partial")
    assert p.returncode == 2, p.stdout + p.stderr
    assert "partly indexed" in p.stderr and "--recover-only" in p.stderr
    with psycopg.connect(env["DATABASE_URL"]) as c:
        assert c.execute("SELECT count(*) FROM eval_runs").fetchone()[0] == 0


def test_eval_refuses_a_contextual_index_missing_contexts(env_with_indexed_gdpr):
    from tests.helpers import GDPR_FILE_SOURCE

    env = env_with_indexed_gdpr
    ingest = glossator("ingest", "gdpr", GDPR_FILE_SOURCE, "--profile", "contextual", env=env)
    assert ingest.returncode == 0, ingest.stdout + ingest.stderr
    with psycopg.connect(env["DATABASE_URL"], autocommit=True) as c:
        c.execute(
            "UPDATE chunks SET context = NULL WHERE id = ("
            "SELECT id FROM chunks WHERE profile = 'contextual' LIMIT 1)"
        )
    p = eval_run(env, "--profile", "contextual", "--name", "partial-ctx")
    assert p.returncode == 2, p.stdout + p.stderr
    assert "partly indexed" in p.stderr


def test_same_name_with_other_questions_is_refused(env_with_indexed_gdpr, tmp_path):
    env = env_with_indexed_gdpr
    first = eval_run(env, "--name", "same")
    assert first.returncode == 0, first.stdout + first.stderr
    edited = tmp_path / "edited.jsonl"
    rows = [json.loads(line) for line in GDPR_ITEMS.read_text().splitlines()]
    rows[0]["question"] = "Una domanda diversa?"
    edited.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    p = eval_run(env, "--name", "same", items=edited)
    assert p.returncode == 2, p.stdout + p.stderr
    assert "different configuration" in p.stderr
    # a subset of the questions (what --corpus filtering does) is a different eval too
    subset = tmp_path / "subset.jsonl"
    subset.write_text(GDPR_ITEMS.read_text().splitlines()[0] + "\n")
    assert eval_run(env, "--name", "same", items=subset).returncode == 2
    # the very same questions resume (here: just report) the eval
    again = eval_run(env, "--name", "same")
    assert again.returncode == 0, again.stdout + again.stderr


def test_unfinished_eval_of_another_version_is_not_awaited(env_with_indexed_gdpr, tmp_path):
    flag, log = tmp_path / "crash", tmp_path / "chat.log"
    flag.touch()
    env = {
        **env_with_indexed_gdpr,
        "GLOSSATOR_CHAT_FACTORY": "tests.fakes:crashing_chat_factory",
        "GLOSSATOR_TEST_CHAT_LOG": str(log),
        "GLOSSATOR_TEST_CRASH_FLAG": str(flag),
        "GLOSSATOR_TEST_CRASH_AT": "1",
    }
    args = ("eval", "run", f"file:{GDPR_ITEMS}", "--strategy", "agentic", "--name", "old1")
    crashed = glossator(*args, env=env)
    assert crashed.returncode == 1, crashed.stdout + crashed.stderr
    with psycopg.connect(env["DATABASE_URL"], autocommit=True) as c:
        c.execute(
            "UPDATE dbos.workflow_status SET application_version = 'older'"
            " WHERE workflow_uuid = 'old1'"
        )
    p = glossator(*args, env=env)
    assert p.returncode == 2, p.stdout + p.stderr
    assert "another glossator version" in p.stderr and "--name" in p.stderr


def test_ask_accepts_the_contextual_profile(env_with_indexed_gdpr):
    from tests.helpers import GDPR_FILE_SOURCE

    env = env_with_indexed_gdpr
    ingest = glossator("ingest", "gdpr", GDPR_FILE_SOURCE, "--profile", "contextual", env=env)
    assert ingest.returncode == 0, ingest.stdout + ingest.stderr
    p = glossator("ask", "gdpr", "consenso", "--profile", "contextual", "--json", env=env)
    assert p.returncode == 0, p.stdout + p.stderr
    citations = json.loads(p.stdout)["citations"]
    assert citations
    with psycopg.connect(env["DATABASE_URL"]) as c:
        profiles = {
            c.execute("SELECT profile FROM chunks WHERE id = %s", (cit["chunk_id"],)).fetchone()[0]
            for cit in citations
        }
    assert profiles == {"contextual"}
    bad = glossator("ask", "gdpr", "consenso", "--profile", "nope", env=env)
    assert bad.returncode == 2
