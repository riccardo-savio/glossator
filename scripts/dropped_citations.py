"""Classify the citations an eval's runs dropped: section ids, unseen chunk ids, or not UUIDs.

Usage: uv run python scripts/dropped_citations.py EVAL_ID [STRATEGY]
"""

import sys
from collections import Counter
from uuid import UUID

from glossator.config import get_settings
from glossator.db.connection import connect
from glossator.runs import get_run, open_client


def classify(conn, raw: str, seen: set[str]) -> str:
    cid = raw.strip().strip("[]").strip().lower()
    try:
        UUID(cid)
    except ValueError:
        return "not a uuid"
    if conn.execute("SELECT 1 FROM sections WHERE id = %s", (cid,)).fetchone():
        row = conn.execute(
            "SELECT count(*) FROM chunks WHERE section_id = %s AND id = ANY(%s::uuid[])",
            (cid, list(seen)),
        ).fetchone()
        return "section id, chunks of it seen" if row[0] else "section id, no chunk of it seen"
    if conn.execute("SELECT 1 FROM chunks WHERE id = %s", (cid,)).fetchone():
        return "chunk id not seen in the run"
    return "unknown uuid"


def main(eval_id: str, strategy: str = "agentic") -> None:
    settings = get_settings()
    counts: Counter[str] = Counter()
    samples: dict[str, list[str]] = {}
    with connect(settings) as conn, open_client(settings) as client:
        run_ids = [
            r[0]
            for r in conn.execute(
                "SELECT run_id FROM eval_results WHERE eval_id = %s AND strategy = %s"
                " AND dropped_citations > 0",
                (eval_id, strategy),
            ).fetchall()
        ]
        for run_id in run_ids:
            result = get_run(client, run_id).result
            if result is None:
                continue
            seen = {cid for cid, _ in result.retrieved}
            for raw in result.dropped_citations:
                kind = classify(conn, raw, seen)
                counts[kind] += 1
                samples.setdefault(kind, []).append(raw)
    print(f"{len(run_ids)} runs with dropped citations")
    for kind, n in counts.most_common():
        print(f"{n:4d}  {kind}  e.g. {samples[kind][:2]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
