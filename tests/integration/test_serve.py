"""`glossator serve` as a real subprocess: DBOS must launch before uvicorn's event loop starts."""

import json
import os
import socket
import subprocess
import tempfile
import time

import httpx
import pytest
from tests.fakes import fake_env
from tests.integration.test_cli import GDPR_FILE_SOURCE, REPO_ROOT, run

pytestmark = pytest.mark.integration


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# `create_app` served by a plain uvicorn, without `glossator serve` launching DBOS first: the
# app's own lifespan must start DBOS.
STANDALONE_APP = (
    "import sys, uvicorn; from glossator.config import get_settings; "
    "from glossator.http_api import create_app; "
    "uvicorn.run(create_app(get_settings()), host='127.0.0.1', port=int(sys.argv[1]))"
)


@pytest.mark.parametrize(
    "command",
    [["glossator", "serve", "--port"], ["python", "-c", STANDALONE_APP]],
    ids=["glossator-serve", "standalone-create-app"],
)
def test_serve_starts_and_answers_an_agentic_ask(make_database, command):
    env = {**os.environ, **fake_env(make_database()), "PYTHONPATH": str(REPO_ROOT)}
    run(["db", "init"], env)
    run(["corpus", "create", "gdpr", "--name", "GDPR", "--lang", "it"], env)
    run(["ingest", "gdpr", GDPR_FILE_SOURCE], env)

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory() as empty_cwd:
        server = subprocess.Popen(
            ["uv", "run", "--project", str(REPO_ROOT), "--no-sync", *command, str(port)],
            cwd=empty_cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            deadline = time.monotonic() + 60
            while True:
                assert server.poll() is None, f"glossator serve exited: {server.stdout.read()}"
                try:
                    if httpx.get(f"{base}/runs", timeout=2).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline, "glossator serve did not start within 60 s"
                time.sleep(0.5)

            accepted = httpx.post(
                f"{base}/ask",
                json={"question": "consenso", "corpus_id": "gdpr", "strategy": "agentic"},
                timeout=30,
            )
            assert accepted.status_code == 202
            run_id = accepted.json()["run_id"]

            done = None
            with httpx.stream("GET", f"{base}/runs/{run_id}/events", timeout=60) as stream:
                event = None
                for line in stream.iter_lines():
                    if line.startswith("event: "):
                        event = line.removeprefix("event: ")
                    elif line.startswith("data: ") and event == "done":
                        done = json.loads(line.removeprefix("data: "))
                        break
            assert done is not None and done["status"] == "SUCCESS"
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
