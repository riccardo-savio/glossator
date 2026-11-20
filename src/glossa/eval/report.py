"""Markdown report of evals: quality, tokens, latency and DBOS overhead per strategy and profile."""

import statistics
from collections import defaultdict
from collections.abc import Iterable

from pydantic import BaseModel

from glossa.eval.store import EvalResultRow
from glossa.inference.base import Usage

STRATEGY_ORDER = ["dense", "hybrid", "hybrid+rerank", "agentic"]
PROFILE_ORDER = ["plain", "contextual"]
MISSING = "–"


class Prices(BaseModel):
    """USD per million tokens."""

    input_per_m: float
    output_per_m: float


class ReportRow(BaseModel):
    dataset: str
    strategy: str
    profile: str
    n: int
    errors: int
    recall: float | None = None
    exact_match: float | None = None
    f1: float | None = None
    correct: float | None = None
    faithful: float | None = None
    citation_validity: float | None = None
    prompt_tokens: float | None = None
    completion_tokens: float | None = None
    llm_calls: float | None = None
    steps: float | None = None
    latency_p50_s: float | None = None
    overhead_p50_ms: float | None = None


def _mean(values: Iterable[float | bool | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return statistics.fmean(present) if present else None


def _median(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def _rank(order: list[str], value: str) -> tuple[int, str]:
    return (order.index(value) if value in order else len(order), value)


def aggregate(rows: list[EvalResultRow], datasets: dict[str, str]) -> list[ReportRow]:
    """One row per (dataset, strategy, profile); metrics average the ok rows, ignoring None."""
    groups: dict[tuple[str, str, str], list[EvalResultRow]] = defaultdict(list)
    for r in rows:
        groups[(datasets.get(r.eval_id, r.eval_id), r.strategy, r.profile)].append(r)
    out = []
    for (dataset, strategy, profile), group in groups.items():
        ok = [r for r in group if r.ok]
        cites = sum(r.citations or 0 for r in ok)
        dropped = sum(r.dropped_citations or 0 for r in ok)
        has_cites = any(r.citations is not None for r in ok) and cites + dropped > 0
        latency = _median(r.latency_ms for r in ok)
        out.append(
            ReportRow(
                dataset=dataset,
                strategy=strategy,
                profile=profile,
                n=len(group),
                errors=len(group) - len(ok),
                recall=_mean(r.support_recall for r in ok),
                exact_match=_mean(r.exact_match for r in ok),
                f1=_mean(r.f1 for r in ok),
                correct=_mean(r.correct for r in ok),
                faithful=_mean(r.faithful for r in ok),
                citation_validity=cites / (cites + dropped) if has_cites else None,
                prompt_tokens=_mean(r.prompt_tokens for r in ok),
                completion_tokens=_mean(r.completion_tokens for r in ok),
                llm_calls=_mean(r.llm_calls for r in ok),
                steps=_mean(r.steps for r in ok),
                latency_p50_s=latency / 1000 if latency is not None else None,
                overhead_p50_ms=_median(r.overhead_ms for r in ok),
            )
        )
    out.sort(
        key=lambda r: (
            r.dataset,
            _rank(STRATEGY_ORDER, r.strategy),
            _rank(PROFILE_ORDER, r.profile),
        )
    )
    return out


def _fmt(value: float | None, digits: int) -> str:
    return MISSING if value is None else f"{value:.{digits}f}"


def _table(header: list[str], body: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return lines


def _usd(tokens_in: float, tokens_out: float, prices: Prices) -> str:
    return f"{(tokens_in * prices.input_per_m + tokens_out * prices.output_per_m) / 1e6:.4f}"


def render_markdown(
    rows: list[ReportRow],
    index_costs: dict[tuple[str, str], dict[str, Usage]],
    prices: Prices | None,
) -> str:
    """The results table, then the per-corpus, per-profile cost of building the index."""
    header = (
        "dataset strategy profile n err recall EM F1 correct faithful".split()
        + ["cit. valid", "tok in", "tok out", "LLM calls", "steps"]
        + ["p50 latency (s)", "p50 DBOS overhead (ms)"]
    )
    if prices:
        header.append("USD/q")
    body = []
    for r in rows:
        cells = [
            r.dataset,
            r.strategy,
            r.profile,
            str(r.n),
            str(r.errors),
            _fmt(r.recall, 2),
            _fmt(r.exact_match, 2),
            _fmt(r.f1, 2),
            _fmt(r.correct, 2),
            _fmt(r.faithful, 2),
            _fmt(r.citation_validity, 2),
            _fmt(r.prompt_tokens, 0),
            _fmt(r.completion_tokens, 0),
            _fmt(r.llm_calls, 0),
            _fmt(r.steps, 1),
            _fmt(r.latency_p50_s, 1),
            _fmt(r.overhead_p50_ms, 0),
        ]
        if prices:
            has = r.prompt_tokens is not None and r.completion_tokens is not None
            cells.append(
                _usd(r.prompt_tokens, r.completion_tokens, prices)  # type: ignore[arg-type]
                if has
                else MISSING
            )
        body.append(cells)
    lines = _table(header, body)

    cost_header = [
        "corpus",
        "profile",
        "embedding tokens",
        "context tokens in",
        "context tokens out",
        "context calls",
    ]
    if prices:
        cost_header.append("USD")
    cost_body = []
    for (corpus, profile), kinds in sorted(
        index_costs.items(), key=lambda kv: (kv[0][0], _rank(PROFILE_ORDER, kv[0][1]))
    ):
        embed, context = kinds.get("embed"), kinds.get("context")
        cells = [
            corpus,
            profile,
            str(embed.prompt_tokens) if embed else MISSING,
            str(context.prompt_tokens) if context else MISSING,
            str(context.completion_tokens) if context else MISSING,
            str(context.calls) if context else MISSING,
        ]
        if prices:
            tin = (embed.prompt_tokens if embed else 0) + (context.prompt_tokens if context else 0)
            tout = context.completion_tokens if context else 0
            cells.append(_usd(tin, tout, prices))
        cost_body.append(cells)
    if cost_body:
        lines += ["", "Index cost per corpus and profile:", ""] + _table(cost_header, cost_body)
    return "\n".join(lines) + "\n"
