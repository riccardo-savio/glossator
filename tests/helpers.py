"""Helpers shared by the tests that drive real ``glossator`` subprocesses."""

import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1]
GDPR_FILE_SOURCE = f"file:{REPO_ROOT / 'tests' / 'fixtures' / 'eurlex' / 'gdpr_excerpt.html'}"
GDPR_ITEMS = REPO_ROOT / "tests" / "fixtures" / "eval" / "gdpr_items.jsonl"


def glossator(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Run the ``glossator`` CLI in a subprocess from the repository root."""
    return subprocess.run(
        ["uv", "run", "--no-sync", "glossator", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def wait_terminal(client, run_id, timeout=10.0):
    """Poll ``GET /runs/{id}`` until the run reaches a terminal status and return its detail."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"/runs/{run_id}").json()
        if run["status"] in {"SUCCESS", "ERROR", "CANCELLED"}:
            return run
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} did not finish")
