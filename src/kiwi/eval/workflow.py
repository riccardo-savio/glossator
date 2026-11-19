"""Durable evaluation: one ``ask_wf`` run per question × strategy × profile, then a score each.

The runs are child workflows on the rate-limited ``eval`` queue, with deterministic ids
(``child_run_id``): a crashed eval resumes its runs instead of paying for them again, and
an eval started again under the same id finds its recorded result. Each run is scored by
``score_step``, which writes one ``eval_results`` row; the body only enqueues, waits and
counts, so it branches on inputs and step outputs alone.
"""

from typing import get_args

import psycopg
from dbos import DBOS, SetWorkflowID
from pydantic import BaseModel, field_validator

from kiwi.answer import AskResult
from kiwi.errors import KiwiError
from kiwi.eval.datasets import DatasetKind, EvalItem
from kiwi.eval.judge import get_judge_model, judge_answer
from kiwi.eval.metrics import dbos_overhead_ms, exact_match, f1_score, support_recall
from kiwi.eval.store import EvalResultRow, save_eval_run, save_result
from kiwi.store.repository import chunks_by_ids
from kiwi.store.sections import section_keys_for_chunks
from kiwi.strategies.base import AskRequest
from kiwi.workflows.ask import ask_wf
from kiwi.workflows.runtime import current_settings, eval_queue, open_connection

STRATEGIES: tuple[str, ...] = get_args(AskRequest.model_fields["strategy"].annotation)
PROFILES = ("plain", "contextual")


class EvalConfig(BaseModel):
    eval_id: str
    dataset: str
    kind: DatasetKind
    strategies: list[str]
    profiles: list[str]
    top_k: int = 8
    max_steps: int = 8
    max_tokens: int = 100_000

    @field_validator("strategies")
    @classmethod
    def _known_strategies(cls, v: list[str]) -> list[str]:
        return _known(v, STRATEGIES, "strategy")

    @field_validator("profiles")
    @classmethod
    def _known_profiles(cls, v: list[str]) -> list[str]:
        return _known(v, PROFILES, "profile")


def _known(values: list[str], valid: tuple[str, ...], what: str) -> list[str]:
    if not values:
        raise ValueError(f"at least one {what} is required")
    for value in values:
        if value not in valid:
            raise ValueError(f"unknown {what} {value!r}; valid: {', '.join(valid)}")
    return list(dict.fromkeys(values))


class EvalSummary(BaseModel):
    eval_id: str
    runs: int
    failed: int


def child_run_id(eval_id: str, question_id: str, strategy: str, profile: str) -> str:
    """Workflow id of the ask run of one question, strategy and profile of an eval."""
    return f"{eval_id}:{question_id}:{strategy}:{profile}"


@DBOS.step()
def start_eval_step(config: EvalConfig) -> None:
    """Record the eval; ``ConfigError`` if its id exists with another configuration."""
    with open_connection() as conn:
        save_eval_run(
            conn,
            config.eval_id,
            config.dataset,
            config.kind,
            config.model_dump(exclude={"eval_id"}),
        )


@DBOS.step()
def score_step(
    config: EvalConfig,
    item: EvalItem,
    strategy: str,
    profile: str,
    run_id: str,
    result: AskResult | None,
    error: str | None,
) -> bool:
    """Score one run and save its row; return whether the run succeeded.

    The judge's tokens are the cost of the evaluation, not of the run: they stay out of
    the row. A judge that fails leaves ``correct``/``faithful`` empty and notes why in
    ``error``, without failing the run or the eval.
    """
    row = EvalResultRow(
        eval_id=config.eval_id,
        question_id=item.id,
        strategy=strategy,
        profile=profile,
        corpus_id=item.corpus_id,
        run_id=run_id,
        tags=item.tags,
        ok=result is not None and error is None,
        error=error,
    )
    with open_connection() as conn:
        if result is not None and error is None:
            row = _scored(conn, config, item, run_id, result, row)
        save_result(conn, row)
    return row.ok


def _scored(
    conn: psycopg.Connection,
    config: EvalConfig,
    item: EvalItem,
    run_id: str,
    result: AskResult,
    row: EvalResultRow,
) -> EvalResultRow:
    """``row`` with the metrics of a successful run."""
    seen = [cid for cid, _ in result.retrieved]
    keys = section_keys_for_chunks(conn, seen)
    scores: dict = {
        "answer": result.answer,
        "support_recall": support_recall(
            item.gold_section_keys, [keys[c] for c in seen if c in keys]
        ),
        "citations": len(result.citations),
        "dropped_citations": len(result.dropped_citations),
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "llm_calls": result.usage.calls,
        "steps": result.steps,
        "chunks_seen": len(result.retrieved),
        "latency_ms": sum(result.timings_ms.values()),
        "overhead_ms": dbos_overhead_ms(
            DBOS.list_workflow_steps(run_id, load_output=False), result.timings_ms
        ),
        "budget_exhausted": result.budget_exhausted,
    }
    if config.kind == "benchmark":
        scores["exact_match"] = exact_match(result.answer, item.reference_answer)
        scores["f1"] = f1_score(result.answer, item.reference_answer)
    else:
        cited = chunks_by_ids(conn, [c.chunk_id for c in result.citations])
        sources = [(c.heading, c.text) for c in cited]
        try:
            correct, faithful, _ = judge_answer(
                get_judge_model(current_settings()), item, result.answer, sources
            )
            scores |= {"correct": correct, "faithful": faithful}
        except KiwiError as exc:
            scores["error"] = f"judge failed: {type(exc).__name__}: {exc}"
    return row.model_copy(update=scores)


@DBOS.workflow()
def eval_wf(config: EvalConfig, items: list[EvalItem]) -> EvalSummary:
    """Run every item × strategy × profile on the eval queue and score each run, in order."""
    start_eval_step(config)
    queue = eval_queue()
    answer_format = "short" if config.kind == "benchmark" else "prose"
    runs = []
    for item in items:
        for strategy in config.strategies:
            for profile in config.profiles:
                run_id = child_run_id(config.eval_id, item.id, strategy, profile)
                request = AskRequest(
                    question=item.question,
                    corpus_id=item.corpus_id,
                    strategy=strategy,
                    profile=profile,
                    top_k=config.top_k,
                    max_steps=config.max_steps,
                    max_tokens=config.max_tokens,
                    answer_format=answer_format,
                )
                with SetWorkflowID(run_id):
                    handle = queue.enqueue(ask_wf, request)
                runs.append((item, strategy, profile, run_id, handle))
    failed = 0
    for item, strategy, profile, run_id, handle in runs:
        result: AskResult | None = None
        error: str | None = None
        try:
            # Checkpointed: on replay the recorded result (or error) comes back.
            result = handle.get_result()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if not score_step(config, item, strategy, profile, run_id, result, error):
            failed += 1
    return EvalSummary(eval_id=config.eval_id, runs=len(runs), failed=failed)
