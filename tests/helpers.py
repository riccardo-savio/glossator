"""Helpers shared by the tests that drive real ``glossa`` subprocesses."""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1]
GDPR_FILE_SOURCE = f"file:{REPO_ROOT / 'tests' / 'fixtures' / 'eurlex' / 'gdpr_excerpt.html'}"
GDPR_ITEMS = REPO_ROOT / "tests" / "fixtures" / "eval" / "gdpr_items.jsonl"


def glossa(*args: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Run the ``glossa`` CLI in a subprocess from the repository root."""
    return subprocess.run(
        ["uv", "run", "--no-sync", "glossa", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
