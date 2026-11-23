"""An agent run killed mid-way is resumed without repeating the completed model calls.

Real ``glossa`` subprocesses on a database of their own (see test_ingest_crash_recovery.py).
"""

import json

import pytest
from tests.helpers import glossa

pytestmark = pytest.mark.integration


def test_agent_resumes_without_repeating_llm_calls(env_with_indexed_gdpr, tmp_path):
    log, flag = tmp_path / "chat.log", tmp_path / "crash"
    flag.touch()
    env = {
        **env_with_indexed_gdpr,
        "GLOSSA_CHAT_FACTORY": "tests.fakes:crashing_chat_factory",
        "GLOSSA_TEST_CHAT_LOG": str(log),
        "GLOSSA_TEST_CRASH_FLAG": str(flag),
    }
    crashed = glossa("ask", "gdpr", "consenso", "--strategy", "agentic", env=env)
    assert crashed.returncode == 1, crashed.stdout + crashed.stderr
    assert not flag.exists()

    listed = glossa("runs", "list", "--json", env=env)
    run_id = json.loads(listed.stdout)[0]["run_id"]
    pending = json.loads(glossa("runs", "show", run_id, "--json", env=env).stdout)
    assert pending["status"] == "PENDING"  # show does not resume the run

    recovered = glossa("runs", "recover", env=env)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    done = json.loads(glossa("runs", "show", run_id, "--json", env=env).stdout)
    assert done["status"] == "SUCCESS" and done["result"]["citations"]
    assert len(log.read_text().splitlines()) == 3  # turn 1 not repeated: 2 + 1, not 4
    assert [s["name"] for s in done["steps"]].count("agent_turn_step") == 2


def test_auto_resumes_after_route_step_without_calling_router_again(
    env_with_indexed_gdpr, tmp_path
):
    log, router_log, flag = tmp_path / "chat.log", tmp_path / "router.log", tmp_path / "crash"
    flag.touch()
    env = {
        **env_with_indexed_gdpr,
        "GLOSSA_CHAT_FACTORY": "tests.fakes:crashing_chat_factory",
        "GLOSSA_ROUTER_FACTORY": "tests.fakes:scripted_router_factory",
        "GLOSSA_TEST_ROUTES": json.dumps([{"route": "agent", "reason": "serve l'agente"}] * 3),
        "GLOSSA_TEST_ROUTER_LOG": str(router_log),
        "GLOSSA_TEST_CHAT_LOG": str(log),
        "GLOSSA_TEST_CRASH_FLAG": str(flag),
    }
    crashed = glossa("ask", "gdpr", "consenso", "--strategy", "auto", env=env)
    assert crashed.returncode == 1, crashed.stdout + crashed.stderr
    assert not flag.exists()
    assert len(router_log.read_text().splitlines()) == 1

    run_id = json.loads(glossa("runs", "list", "--json", env=env).stdout)[0]["run_id"]
    recovered = glossa("runs", "recover", env=env)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    done = json.loads(glossa("runs", "show", run_id, "--json", env=env).stdout)
    assert done["status"] == "SUCCESS" and done["result"]["route"]["route"] == "agent"
    assert len(router_log.read_text().splitlines()) == 1  # the router is not asked again
    names = [s["name"] for s in done["steps"]]
    assert names.count("retrieve_step") == 1 and names.count("route_step") == 1
