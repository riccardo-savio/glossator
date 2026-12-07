import pytest

from glossator.eval.metrics import (
    citation_validity,
    dbos_overhead_ms,
    exact_match,
    f1_score,
    normalize_answer,
    support_recall,
)


@pytest.mark.parametrize(
    "pred,gold,em,f1",
    [
        ("The Eiffel Tower.", "eiffel tower", 1.0, 1.0),
        ("Paris France", "Paris", 0.0, 2 / 3),
        ("yes", "no", 0.0, 0.0),
        ("no it is", "no", 0.0, 0.0),
        ("", "paris", 0.0, 0.0),
        ("noanswer", "noanswer", 1.0, 1.0),
    ],
)
def test_em_f1(pred, gold, em, f1):
    assert exact_match(pred, gold) == em and f1_score(pred, gold) == pytest.approx(f1)


def test_normalize_answer():
    assert normalize_answer("  An  Apple, a DAY! ") == "apple day"


def test_support_recall_uses_hierarchy():
    assert support_recall(["art-6", "art-9"], ["art-6/par-1", "art-60"]) == 0.5
    assert support_recall([], ["x"]) == 0.0


def test_citation_validity():
    assert citation_validity(3, 1) == 0.75
    assert citation_validity(0, 0) is None
    assert citation_validity(0, 2) == 0.0


def test_overhead_is_span_minus_measured():
    steps = [
        {"started_at_epoch_ms": 0, "completed_at_epoch_ms": 400},
        {"started_at_epoch_ms": 450, "completed_at_epoch_ms": 1000},
        {"started_at_epoch_ms": None, "completed_at_epoch_ms": None},
    ]
    assert dbos_overhead_ms(steps, {"retrieve": 300, "generate": 400}) == 300
    assert dbos_overhead_ms(steps, {"generate": 5000}) == 0
    assert dbos_overhead_ms([{"started_at_epoch_ms": None}], {"x": 1}) == 0
