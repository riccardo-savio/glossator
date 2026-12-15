import pytest

from glossator.eval.report import Prices, aggregate, render_markdown
from glossator.eval.store import EvalResultRow
from glossator.inference.base import Usage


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
    rows = [row(strategy=s) for s in ("auto", "long-context", "agentic", "dense", "hybrid+rerank")]
    got = [r.strategy for r in aggregate(rows, {"e": "d"})]
    assert got == ["dense", "hybrid+rerank", "agentic", "long-context", "auto"]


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


def _q(qid, strategy, **kw):
    return row(question_id=qid, strategy=strategy, **kw)


def test_is_right_uses_f1_threshold_on_benchmarks_and_judge_otherwise():
    from glossator.eval.report import is_right

    assert is_right(row(f1=0.5)) is True and is_right(row(f1=0.49)) is False
    assert is_right(row(correct=True)) is True and is_right(row(correct=False)) is False
    assert is_right(row()) is None and is_right(row(ok=False, f1=1.0)) is None


def test_router_rows_missed_wasted_and_branches():
    from glossator.eval.report import router_rows

    rows = [
        # q1: routed to answer, wrong; agentic right -> missed
        _q("q1", "auto", route="answer", correct=False, router_prompt_tokens=10),
        _q("q1", "hybrid", correct=False),
        _q("q1", "agentic", correct=True),
        # q2: routed to agent although hybrid was right -> wasted
        _q("q2", "auto", route="agent", correct=True, router_prompt_tokens=20),
        _q("q2", "hybrid", correct=True),
        _q("q2", "agentic", correct=True),
        # q3: routed to answer, right
        _q("q3", "auto", route="answer", correct=True, router_prompt_tokens=30),
        _q("q3", "hybrid", correct=True),
        # q4: auto without a hybrid/agentic pair: no missed/wasted verdict
        _q("q4", "auto", route="agent", correct=False, router_prompt_tokens=40),
    ]
    [r] = router_rows(rows, {"e": "eu-law"})
    assert (r.dataset, r.profile, r.n) == ("eu-law", "plain", 4)
    assert r.agent_share == 0.5
    assert r.right_answer_branch == 0.5 and r.right_agent_branch == 0.5
    assert r.missed == 1 and r.wasted == 1
    assert r.router_tokens_in == 25


def test_router_rows_pair_across_evals_of_the_same_dataset():
    from glossator.eval.report import router_rows

    rows = [
        _q("q1", "auto", eval_id="tune", route="answer", f1=0.0),
        _q("q1", "agentic", eval_id="base", f1=1.0),
    ]
    [r] = router_rows(rows, {"tune": "hotpotqa:200", "base": "hotpotqa:200"})
    assert r.missed == 1


def test_agent_share_by_tag():
    from glossator.eval.report import router_rows

    rows = [
        _q("a", "auto", route="agent", tags=["reference"]),
        _q("b", "auto", route="answer", tags=["reference"]),
        _q("c", "auto", route="answer", tags=["single"]),
    ]
    [r] = router_rows(rows, {"e": "eu-law"})
    assert r.agent_share_by_tag == {"reference": 0.5, "single": 0.0}


def test_report_renders_router_table_only_with_auto_rows():
    from glossator.eval.report import router_rows

    plain = [row(strategy="hybrid", correct=True)]
    assert "Router" not in render_markdown(aggregate(plain, {}), {}, None, router_rows(plain, {}))
    with_auto = plain + [row(strategy="auto", route="agent", correct=True)]
    md = render_markdown(aggregate(with_auto, {}), {}, None, router_rows(with_auto, {}))
    assert "Router" in md and "agent share" in md and "| auto |" in md


def test_router_rows_split_model_and_router_tokens():
    from glossator.eval.report import router_rows

    rows = [
        _q("a", "auto", route="agent", prompt_tokens=9000, router_prompt_tokens=4000),
        _q("b", "auto", route="answer", prompt_tokens=3000, router_prompt_tokens=1000),
    ]
    [r] = router_rows(rows, {"e": "d"})
    assert r.router_tokens_in == 2500 and r.model_tokens_in == 3500
    md = render_markdown(aggregate(rows, {}), {}, None, [r])
    assert "model tok in" in md and "| 3500 |" in md


def test_auto_runs_of_different_routers_are_reported_apart():
    from glossator.eval.report import router_rows

    rows = [
        _q("q1", "agentic", f1=1.0),
        _q("q1", "auto", eval_id="c", route="answer", f1=0.0, router="chat m"),
        _q("q1", "auto", eval_id="s", route="agent", f1=1.0, router="systemone w 0.5"),
    ]
    datasets = {"e": "d", "c": "d", "s": "d"}
    strategies = [r.strategy for r in aggregate(rows, datasets)]
    assert strategies == ["agentic", "auto (chat m)", "auto (systemone w 0.5)"]
    chat, s1 = router_rows(rows, datasets)
    assert (chat.strategy, chat.missed, chat.agent_share) == ("auto (chat m)", 1, 0.0)
    assert (s1.strategy, s1.agent_share) == ("auto (systemone w 0.5)", 1.0)
    md = render_markdown(aggregate(rows, datasets), {}, None, [chat, s1])
    assert "| auto (systemone w 0.5) |" in md
