"""Markdown report of evals: quality, tokens, latency and DBOS overhead per strategy and profile."""

import statistics
from collections import defaultdict
from collections.abc import Iterable

from pydantic import BaseModel

from glossator.eval.store import EvalResultRow
from glossator.inference.base import Usage

STRATEGY_ORDER = ["dense", "hybrid", "hybrid+rerank", "agentic", "long-context", "auto"]
RIGHT_F1 = 0.5  # a benchmark answer counts as right from this F1 on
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
    base = value.split(" (", 1)[0]  # "auto (chat m)" ranks as "auto"
    return (order.index(base) if base in order else len(order), value)


def strategy_label(row: EvalResultRow) -> str:
    """The strategy, with the router for auto runs that recorded one: ``auto (chat m)``."""
    if row.strategy == "auto" and row.router:
        return f"auto ({row.router})"
    return row.strategy


def aggregate(rows: list[EvalResultRow], datasets: dict[str, str]) -> list[ReportRow]:
    """One row per (dataset, strategy, profile); metrics average the ok rows, ignoring None.

    Auto runs are grouped by router too (``strategy_label``)."""
    groups: dict[tuple[str, str, str], list[EvalResultRow]] = defaultdict(list)
    for r in rows:
        groups[(datasets.get(r.eval_id, r.eval_id), strategy_label(r), r.profile)].append(r)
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


class RouterRow(BaseModel):
    """How the auto router chose, per dataset, router and profile."""

    dataset: str
    profile: str
    strategy: str = "auto"  # with the router, as ``strategy_label`` writes it
    n: int
    agent_share: float | None = None
    right_answer_branch: float | None = None
    right_agent_branch: float | None = None
    missed: int = 0
    wasted: int = 0
    router_tokens_in: float | None = None
    model_tokens_in: float | None = None  # input tokens of the run without the router's
    agent_share_by_tag: dict[str, float] = {}


def is_right(row: EvalResultRow) -> bool | None:
    """Benchmarks: F1 >= ``RIGHT_F1``; judged datasets: the judge's ``correct``."""
    if not row.ok:
        return None
    if row.f1 is not None:
        return row.f1 >= RIGHT_F1
    return row.correct


def router_rows(rows: list[EvalResultRow], datasets: dict[str, str]) -> list[RouterRow]:
    """One row per (dataset, profile) with auto runs.

    Missed: routed to ``answer``, not right, while ``agentic`` was right on the same question.
    Wasted: routed to ``agent`` while ``hybrid`` was right. Runs pair by (dataset, question,
    profile) across all the given evals, so a tuning eval of auto alone pairs with a baseline.
    """

    def ds(r: EvalResultRow) -> str:
        return datasets.get(r.eval_id, r.eval_id)

    right: dict[tuple[str, str, str, str], bool | None] = {
        (ds(r), r.question_id, r.profile, r.strategy): is_right(r) for r in rows
    }
    groups: dict[tuple[str, str, str], list[EvalResultRow]] = defaultdict(list)
    for r in rows:
        if r.strategy == "auto" and r.ok and r.route is not None:
            groups[(ds(r), strategy_label(r), r.profile)].append(r)
    out = []
    for (dataset, strategy, profile), group in groups.items():
        answered = [r for r in group if r.route == "answer"]
        agented = [r for r in group if r.route == "agent"]
        missed = sum(
            1
            for r in answered
            if is_right(r) is False and right.get((dataset, r.question_id, profile, "agentic"))
        )
        wasted = sum(1 for r in agented if right.get((dataset, r.question_id, profile, "hybrid")))
        tags: dict[str, list[bool]] = defaultdict(list)
        for r in group:
            for tag in r.tags:
                tags[tag].append(r.route == "agent")
        out.append(
            RouterRow(
                dataset=dataset,
                strategy=strategy,
                profile=profile,
                n=len(group),
                agent_share=len(agented) / len(group),
                right_answer_branch=_mean(is_right(r) for r in answered),
                right_agent_branch=_mean(is_right(r) for r in agented),
                missed=missed,
                wasted=wasted,
                router_tokens_in=_mean(r.router_prompt_tokens for r in group),
                model_tokens_in=_mean(
                    r.prompt_tokens - (r.router_prompt_tokens or 0)
                    for r in group
                    if r.prompt_tokens is not None
                ),
                agent_share_by_tag={t: statistics.fmean(v) for t, v in sorted(tags.items())},
            )
        )
    out.sort(key=lambda r: (r.dataset, r.strategy, _rank(PROFILE_ORDER, r.profile)))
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
    router: list[RouterRow] | None = None,
) -> str:
    """The results table, the router table (if any auto run), then the index build costs."""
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
    if router:
        lines += ["", "Router (strategy auto):", ""] + _router_table(router)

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


def _router_table(rows: list[RouterRow]) -> list[str]:
    header = ["dataset", "strategy", "profile", "n", "agent share", "right (answer)"]
    header += ["right (agent)", "missed", "wasted", "router tok in", "model tok in"]
    header += ["agent share by tag"]
    body = [
        [
            r.dataset,
            r.strategy,
            r.profile,
            str(r.n),
            _fmt(r.agent_share, 2),
            _fmt(r.right_answer_branch, 2),
            _fmt(r.right_agent_branch, 2),
            str(r.missed),
            str(r.wasted),
            _fmt(r.router_tokens_in, 0),
            _fmt(r.model_tokens_in, 0),
            ", ".join(f"{t} {v:.2f}" for t, v in r.agent_share_by_tag.items()) or MISSING,
        ]
        for r in rows
    ]
    return _table(header, body)
