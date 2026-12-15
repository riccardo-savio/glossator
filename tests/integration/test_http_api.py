"""HTTP API: run status and SSE step streaming."""

import json
import threading

import pytest
from fastapi.testclient import TestClient
from tests.fakes import calls
from tests.helpers import wait_terminal

from glossator.http_api import create_app

pytestmark = pytest.mark.integration


@pytest.fixture
def client(dbos_runtime):
    with TestClient(create_app(dbos_runtime, poll_s=0.05)) as c:
        yield c


def parse_sse(lines):
    """Yield (event, data) for each SSE frame in an iterable of lines."""
    event = None
    for line in lines:
        if line.startswith("event: "):
            event = line[len("event: ") :]
        elif line.startswith("data: "):
            yield event, json.loads(line[len("data: ") :])
            event = None


def test_post_ask_then_get_run(client, indexed_gdpr):
    r = client.post(
        "/ask", json={"question": "consenso", "corpus_id": "gdpr", "strategy": "agentic"}
    )
    assert r.status_code == 202
    run = wait_terminal(client, r.json()["run_id"])
    assert run["status"] == "SUCCESS" and run["result"]["citations"]
    assert client.get("/runs?limit=5").json()[0]["run_id"] == run["run_id"]


def test_unknown_corpus_is_404_and_starts_nothing(client, conn):
    before = len(client.get("/runs?limit=100").json())
    r = client.post("/ask", json={"question": "x", "corpus_id": "nope"})
    assert r.status_code == 404
    assert "nope" in r.json()["detail"]
    assert len(client.get("/runs?limit=100").json()) == before


def test_runs_limit_is_validated(client):
    assert client.get("/runs?limit=0").status_code == 422
    assert client.get("/runs?limit=501").status_code == 422


def test_unknown_run_is_404(client):
    assert client.get("/runs/nope").status_code == 404
    assert client.get("/runs/nope/events").status_code == 404


def test_empty_question_is_422(client):
    assert client.post("/ask", json={"question": " ", "corpus_id": "gdpr"}).status_code == 422


def test_sse_streams_live_steps_then_done(client, indexed_gdpr, scripted_chat):
    scripted_chat.gate = threading.Event()
    scripted_chat.responses = [calls(("answer", {"text": "x", "citations": []}))]
    run_id = client.post(
        "/ask", json={"question": "q", "corpus_id": "gdpr", "strategy": "agentic"}
    ).json()["run_id"]
    events = []
    with client.stream("GET", f"/runs/{run_id}/events") as s:
        assert s.headers["content-type"].startswith("text/event-stream")
        assert s.headers["cache-control"] == "no-cache"
        for event, data in parse_sse(s.iter_lines()):
            events.append((event, data))
            if event == "step" and data["name"] == "capabilities_step":
                scripted_chat.gate.set()
    assert [d["name"] for e, d in events if e == "step"] == [
        "corpus_step",
        "capabilities_step",
        "agent_turn_step",
    ]
    assert events[-1][0] == "done" and events[-1][1]["status"] == "SUCCESS"


def test_sse_on_finished_run_replays_all_steps(client, indexed_gdpr):
    run_id = client.post("/ask", json={"question": "consenso", "corpus_id": "gdpr"}).json()[
        "run_id"
    ]
    detail = wait_terminal(client, run_id)
    with client.stream("GET", f"/runs/{run_id}/events") as s:
        events = list(parse_sse(s.iter_lines()))
    assert len([e for e, _ in events if e == "step"]) == len(detail["steps"])
    assert events[-1][0] == "done"


def test_http_ask_defaults_to_auto(client, indexed_gdpr):
    r = client.post("/ask", json={"question": "consenso", "corpus_id": "gdpr"})
    assert r.status_code == 202
    run = wait_terminal(client, r.json()["run_id"])
    assert run["status"] == "SUCCESS" and run["result"]["route"]["route"] == "answer"


def test_corpora_lists_profiles(client, indexed_gdpr, empty_corpus_it):
    body = {c["id"]: c for c in client.get("/corpora").json()}
    assert body["gdpr"]["language"] == "it" and body["gdpr"]["name"] == "gdpr"
    assert [p["name"] for p in body["gdpr"]["profiles"]] == ["plain"]
    assert body["gdpr"]["profiles"][0]["chunks"] > 0
    assert body["vuoto"]["profiles"] == []


def test_chunk_by_id(client, indexed_gdpr, conn):
    cid = str(conn.execute("SELECT id FROM chunks LIMIT 1").fetchone()[0])
    body = client.get(f"/chunks/{cid}").json()
    assert body["id"] == cid and body["corpus_id"] == "gdpr" and body["profile"] == "plain"
    assert body["text"] and "heading" in body and body["context"] is None


def test_unknown_chunk_is_404(client, conn):
    r = client.get("/chunks/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404 and "chunk not found" in r.json()["detail"]


def test_malformed_chunk_id_is_422(client):
    assert client.get("/chunks/not-a-uuid").status_code == 422


def test_runs_exclude_eval_param(client):
    assert client.get("/runs?exclude_eval=true&limit=5").status_code == 200
    assert client.get("/runs?exclude_eval=maybe").status_code == 422


@pytest.fixture
def web_client(dbos_runtime, tmp_path):
    build = tmp_path / "dist"
    (build / "assets").mkdir(parents=True)
    (build / "index.html").write_text("<!doctype html><title>glossator</title>")
    (build / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("TOP-SECRET")
    settings = dbos_runtime.model_copy(update={"web_dir": build})
    with TestClient(create_app(settings)) as c:
        yield c


def test_root_and_ui_redirect_to_trailing_slash(web_client):
    for path in ("/", "/ui"):
        r = web_client.get(path, follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"] == "/ui/"


def test_ui_serves_index_assets_and_spa_routes(web_client):
    assert "<title>glossator" in web_client.get("/ui/").text
    assert web_client.get("/ui/assets/app.js").text == "console.log(1)"
    assert "<title>glossator" in web_client.get("/ui/runs/abc:q1:auto:plain").text


def test_ui_index_is_not_cached_and_missing_assets_are_404(web_client):
    for path in ("/ui/", "/ui/runs/abc:q1:auto:plain"):
        r = web_client.get(path)
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-cache"
    assert web_client.get("/ui/assets/missing.js").status_code == 404
    asset = web_client.get("/ui/assets/app.js")
    assert asset.status_code == 200 and asset.text == "console.log(1)"


def test_ui_never_serves_files_outside_the_build(web_client):
    for path in (
        "/ui/%2e%2e/secret.txt",
        "/ui/..%2fsecret.txt",
        "/ui/assets/%2e%2e/%2e%2e/secret.txt",
    ):
        assert "TOP-SECRET" not in web_client.get(path).text


def test_ui_file_helper_rejects_traversal(tmp_path):
    from glossator.http_api import _ui_file

    build = tmp_path / "dist"
    build.mkdir()
    (build / "index.html").write_text("x")
    (tmp_path / "secret.txt").write_text("TOP-SECRET")
    assert _ui_file(build, "../secret.txt") == build.resolve() / "index.html"
    assert _ui_file(build, "index.html") == build.resolve() / "index.html"
    assert _ui_file(tmp_path / "empty", "") is None
    assert _ui_file(build, "a\x00b") == build.resolve() / "index.html"


def test_ui_null_byte_path_falls_back_to_index(web_client):
    r = web_client.get("/ui/%00")
    assert r.status_code == 200 and "<title>glossator" in r.text


def test_api_routes_unchanged_next_to_ui(web_client):
    assert web_client.get("/runs?limit=1").headers["content-type"].startswith("application/json")


def test_ui_not_built_is_503(dbos_runtime, tmp_path):
    with TestClient(create_app(dbos_runtime.model_copy(update={"web_dir": tmp_path}))) as c:
        r = c.get("/ui/")
    assert r.status_code == 503 and "npm run build" in r.text


def test_post_ask_accepts_long_context(client, indexed_gdpr):
    r = client.post(
        "/ask", json={"question": "consenso", "corpus_id": "gdpr", "strategy": "long-context"}
    )
    assert r.status_code == 202
    run = wait_terminal(client, r.json()["run_id"])
    assert run["status"] == "SUCCESS" and run["request"]["strategy"] == "long-context"
