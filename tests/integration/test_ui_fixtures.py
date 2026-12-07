"""The web UI's JSON fixtures come from real runs and are checked against the API's shape.

Regenerate them with `GLOSSATOR_UPDATE_UI_FIXTURES=1 uv run pytest <this file>`.
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.helpers import wait_terminal

from glossator.http_api import create_app

pytestmark = pytest.mark.integration

UPDATE = os.environ.get("GLOSSATOR_UPDATE_UI_FIXTURES") == "1"
FIXTURES = Path(__file__).parents[2] / "web" / "src" / "fixtures"


@pytest.fixture
def client(dbos_runtime):
    with TestClient(create_app(dbos_runtime, poll_s=0.05)) as c:
        yield c


def shape(v):
    if isinstance(v, dict):
        return {k: shape(x) for k, x in v.items()}
    if isinstance(v, list):
        distinct = {json.dumps(shape(x), sort_keys=True) for x in v}
        return [json.loads(s) for s in sorted(distinct)]
    return "null" if v is None else type(v).__name__


def check_or_write(name: str, data) -> None:
    path = FIXTURES / name
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        return
    assert shape(data) == shape(json.loads(path.read_text())), (
        f"{name}: regenerate with GLOSSATOR_UPDATE_UI_FIXTURES=1"
    )


def _run(client, question: str, strategy: str) -> dict:
    r = client.post("/ask", json={"question": question, "corpus_id": "gdpr", "strategy": strategy})
    assert r.status_code == 202
    return wait_terminal(client, r.json()["run_id"])


def test_ui_fixtures_match_the_api(client, indexed_gdpr, scripted_router):
    question = "Quando il trattamento è lecito?"
    scripted_router.decisions = [
        {"route": "answer", "reason": "basta l'art. 6"},
        {"route": "agent", "reason": "manca un articolo"},
    ]
    runs = {
        "hybrid": _run(client, question, "hybrid"),
        "rerank": _run(client, question, "hybrid+rerank"),
        "agentic": _run(client, question, "agentic"),
        "auto-answer": _run(client, question, "auto"),
        "auto-agent": _run(client, question, "auto"),
        "error": _run(client, f"{question} FAIL_ME", "hybrid"),
    }
    assert runs["error"]["status"] == "ERROR"
    assert all(r["status"] == "SUCCESS" for n, r in runs.items() if n != "error")
    for name, run in runs.items():
        check_or_write(f"runs/{name}.json", run)

    corpora = client.get("/corpora").json()
    listing = client.get("/runs?limit=10").json()
    assert corpora and listing
    check_or_write("corpora.json", corpora)
    check_or_write("runs.json", listing)
    chunk_id = runs["hybrid"]["result"]["citations"][0]["chunk_id"]
    check_or_write("chunk.json", client.get(f"/chunks/{chunk_id}").json())
