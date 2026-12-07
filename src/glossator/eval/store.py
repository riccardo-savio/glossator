"""Persistence of evaluations: one ``eval_runs`` row per eval, one ``eval_results`` row per run."""

import json
from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from glossator.errors import ConfigError


class EvalResultRow(BaseModel):
    """Scores of one ask run of an eval; metrics that do not apply (or of a failed run) are None."""

    eval_id: str
    question_id: str
    strategy: str
    profile: str
    corpus_id: str
    run_id: str
    tags: list[str] = []
    ok: bool
    error: str | None = None
    answer: str | None = None
    support_recall: float | None = None
    exact_match: float | None = None
    f1: float | None = None
    correct: bool | None = None
    faithful: bool | None = None
    citations: int | None = None
    dropped_citations: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    llm_calls: int | None = None
    steps: int | None = None
    chunks_seen: int | None = None
    latency_ms: float | None = None
    overhead_ms: float | None = None
    budget_exhausted: bool | None = None
    route: str | None = None
    route_reason: str | None = None
    route_p_agent: float | None = None
    router_prompt_tokens: int | None = None
    router: str | None = None


_COLUMNS = list(EvalResultRow.model_fields)
_KEY = ("eval_id", "question_id", "strategy", "profile")


def save_eval_run(
    conn: psycopg.Connection, eval_id: str, dataset: str, kind: str, config: dict
) -> None:
    """Record an eval; a no-op if it exists with the same configuration, else ``ConfigError``."""
    conn.execute(
        "INSERT INTO eval_runs (id, dataset, kind, config) VALUES (%s, %s, %s, %s)"
        " ON CONFLICT (id) DO NOTHING",
        (eval_id, dataset, kind, Jsonb(config)),
    )
    stored = conn.execute(
        "SELECT dataset, kind, config FROM eval_runs WHERE id = %s", (eval_id,)
    ).fetchone()
    # A JSON round trip makes the given config comparable with the stored one (tuples, etc.).
    if stored != (dataset, kind, json.loads(json.dumps(config))):
        raise ConfigError(f"eval {eval_id!r} already exists with a different configuration")


def save_result(conn: psycopg.Connection, row: EvalResultRow) -> None:
    """Insert or replace the row of (eval, question, strategy, profile)."""
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in _COLUMNS if c not in _KEY)
    conn.execute(
        f"INSERT INTO eval_results ({', '.join(_COLUMNS)})"
        f" VALUES ({', '.join(['%s'] * len(_COLUMNS))})"
        f" ON CONFLICT ({', '.join(_KEY)}) DO UPDATE SET {updates}",
        [getattr(row, c) for c in _COLUMNS],
    )


def load_results(conn: psycopg.Connection, eval_ids: list[str]) -> list[EvalResultRow]:
    """Every row of these evals, ordered by eval, question, strategy and profile."""
    rows = conn.execute(
        f"SELECT {', '.join(_COLUMNS)} FROM eval_results WHERE eval_id = ANY(%s)"
        " ORDER BY eval_id, question_id, strategy, profile",
        (eval_ids,),
    ).fetchall()
    return [EvalResultRow(**dict(zip(_COLUMNS, r, strict=True))) for r in rows]


def list_evals(conn: psycopg.Connection) -> list[tuple[str, str, datetime, int]]:
    """(id, dataset, created_at, scored rows) of every eval, newest first."""
    rows = conn.execute(
        "SELECT r.id, r.dataset, r.created_at, count(e.eval_id) FROM eval_runs r"
        " LEFT JOIN eval_results e ON e.eval_id = r.id"
        " GROUP BY r.id ORDER BY r.created_at DESC, r.id"
    ).fetchall()
    return [(i, d, c, int(n)) for i, d, c, n in rows]


def count_results(conn: psycopg.Connection, eval_id: str) -> int:
    row = conn.execute(
        "SELECT count(*) FROM eval_results WHERE eval_id = %s", (eval_id,)
    ).fetchone()
    return int(row[0])
