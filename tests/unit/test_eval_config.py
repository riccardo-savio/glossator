import pytest
from pydantic import ValidationError

from glossator.eval.workflow import STRATEGIES, EvalConfig, child_run_id


def cfg(**kw) -> EvalConfig:
    base = {"eval_id": "e", "dataset": "d", "kind": "judged", "strategies": ["dense"]}
    return EvalConfig(**{**base, "profiles": ["plain"], **kw})


def test_child_run_id_is_deterministic():
    assert child_run_id("e1", "q1", "hybrid+rerank", "plain") == "e1:q1:hybrid+rerank:plain"


def test_all_six_strategies_are_known():
    assert set(STRATEGIES) == {
        "dense",
        "hybrid",
        "hybrid+rerank",
        "agentic",
        "long-context",
        "auto",
    }
    assert cfg(strategies=list(STRATEGIES), profiles=["plain", "contextual"]).top_k == 8


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("strategies", ["bm25"], "unknown strategy 'bm25'"),
        ("profiles", ["fancy"], "unknown profile 'fancy'"),
        ("strategies", [], "at least one strategy"),
        ("max_steps", 50, "max_steps"),
        ("top_k", 0, "top_k"),
        ("max_tokens", 10, "max_tokens"),
    ],
)
def test_unknown_or_missing_choices_are_rejected(field, value, message):
    with pytest.raises(ValidationError, match=message):
        cfg(**{field: value})


def test_repeated_choices_are_collapsed():
    assert cfg(strategies=["dense", "dense"]).strategies == ["dense"]


def test_eval_default_strategies_exclude_long_context():
    from glossator.eval.workflow import DEFAULT_STRATEGIES

    assert "long-context" in STRATEGIES and "long-context" not in DEFAULT_STRATEGIES
    assert DEFAULT_STRATEGIES == tuple(s for s in STRATEGIES if s != "long-context")
    assert len(DEFAULT_STRATEGIES) == 5
