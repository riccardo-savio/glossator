import pytest

from glossa.eval.report import Prices, aggregate, render_markdown
from glossa.eval.store import EvalResultRow
from glossa.inference.base import Usage


def row(**kw) -> EvalResultRow:
    base = dict(
        eval_id="e",
        question_id="q",
        strategy="hybrid",
        profile="plain",
        corpus_id="c",
        run_id="r",
        ok=True,
    )
    return EvalResultRow(**{**base, **kw})


def test_aggregate_and_render_one_group():
    rows = [
        row(
            strategy="hybrid",
            support_recall=1.0,
            f1=0.5,
            prompt_tokens=100,
            latency_ms=1000,
            overhead_ms=10,
            citations=1,
            dropped_citations=1,
        ),
        row(
            strategy="hybrid",
            support_recall=0.0,
            f1=1.0,
            prompt_tokens=300,
            latency_ms=3000,
            overhead_ms=30,
            citations=1,
            dropped_citations=0,
        ),
        row(strategy="hybrid", ok=False, error="X"),
    ]
    (r,) = aggregate(rows, {"e": "hotpotqa:3"})
    assert (r.n, r.errors, r.recall, r.f1, r.prompt_tokens, r.citation_validity) == (
        3,
        1,
        0.5,
        0.75,
        200,
        pytest.approx(2 / 3),
    )
    md = render_markdown([r], {}, Prices(input_per_m=1.0, output_per_m=2.0))
    assert "| hotpotqa:3 | hybrid | plain | 3 | 1 | 0.50 | – | 0.75 | – | – | 0.67 | 200 |" in md
    assert "USD/q" in md


def test_strategies_sorted_in_canonical_order():
    rows = [row(strategy=s) for s in ("agentic", "dense", "hybrid+rerank")]
    got = [r.strategy for r in aggregate(rows, {"e": "d"})]
    assert got == ["dense", "hybrid+rerank", "agentic"]


def test_judge_failures_are_ignored_in_averages_and_costs_table_renders():
    rows = [
        row(correct=True, faithful=True),
        row(correct=None, faithful=None, error="judge failed: x"),
    ]
    (r,) = aggregate(rows, {"e": "d"})
    assert (r.errors, r.correct, r.faithful) == (0, 1.0, 1.0)
    md = render_markdown(
        [r],
        {("gdpr", "contextual"): {"embed": Usage(50, 0, 2), "context": Usage(400, 80, 7)}},
        None,
    )
    assert "| corpus | profile | embedding tokens | context tokens in |" in md
    assert "| gdpr | contextual | 50 | 400 | 80 | 7 |" in md
    assert "USD" not in md
