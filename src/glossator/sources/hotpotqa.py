"""Download the first questions of HotpotQA (distractor, validation) as JSONL, cached on disk.

Rows come from the Hugging Face datasets-server API; the cache file is what later
evaluation runs read, so it is written once and never refreshed.
"""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import httpx

from glossator.errors import SourceError

ROWS_URL = "https://datasets-server.huggingface.co/rows"
_PARAMS = {"dataset": "hotpotqa/hotpot_qa", "config": "distractor", "split": "validation"}
_PAGE = 100
_TIMEOUT_SECONDS = 30
MAX_QUESTIONS = 2000


def _user_agent() -> str:
    try:
        return f"glossator/{version('glossator')}"
    except PackageNotFoundError:
        return "glossator/unknown"


def cache_path(data_dir: Path, n: int) -> Path:
    return data_dir / "hotpotqa" / f"distractor-validation-{n}.jsonl"


def fetch_hotpotqa(n: int, data_dir: Path) -> str:
    """JSONL of the first ``n`` rows (one ``row`` object per line); cached under ``data_dir``."""
    path = cache_path(data_dir, n)
    hint = f"download the rows manually and save them as JSONL (one row per line) at {path}"
    if not 1 <= n <= MAX_QUESTIONS:
        raise SourceError(f"hotpotqa:<n> needs 1 <= n <= {MAX_QUESTIONS}, got {n}; {hint}")
    if path.exists():
        return path.read_text(encoding="utf-8")
    lines: list[str] = []
    try:
        with httpx.Client(headers={"User-Agent": _user_agent()}, timeout=_TIMEOUT_SECONDS) as http:
            for offset in range(0, n, _PAGE):
                length = min(_PAGE, n - offset)
                response = http.get(
                    ROWS_URL, params={**_PARAMS, "offset": offset, "length": length}
                )
                response.raise_for_status()
                lines += [json.dumps(item["row"]) for item in response.json()["rows"]]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise SourceError(f"could not fetch HotpotQA rows: {exc!r}; {hint}") from exc
    if len(lines) != n:
        raise SourceError(f"HotpotQA returned {len(lines)} rows instead of {n}; {hint}")
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return text
