"""Pure evaluation metrics: answer EM/F1 (SQuAD/HotpotQA), retrieval recall, citations, overhead."""

import re
import string
from collections import Counter

from glossator.eval.datasets import gold_matches

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = set(string.punctuation)
_NO_F1_TOKENS = {"yes", "no", "noanswer"}


def normalize_answer(text: str) -> str:
    """SQuAD normalization: lowercase, strip punctuation and articles, collapse spaces."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    """Token F1; for yes/no/noanswer it equals EM, as in the official HotpotQA script."""
    pred = normalize_answer(prediction)
    ref = normalize_answer(gold)
    if (pred in _NO_F1_TOKENS or ref in _NO_F1_TOKENS) and pred != ref:
        return 0.0
    pred_tokens, ref_tokens = pred.split(), ref.split()
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def support_recall(gold_keys: list[str], seen_section_keys: list[str]) -> float:
    """Fraction of gold keys matched by at least one retrieved section."""
    if not gold_keys:
        return 0.0
    hit = sum(1 for g in gold_keys if any(gold_matches(g, s) for s in seen_section_keys))
    return hit / len(gold_keys)


def citation_validity(valid: int, dropped: int) -> float | None:
    total = valid + dropped
    return None if total == 0 else valid / total


def dbos_overhead_ms(steps: list[dict], timings_ms: dict[str, float]) -> float:
    """Step span (first start to last completion) minus the measured work, never negative."""
    started = [s["started_at_epoch_ms"] for s in steps if s.get("started_at_epoch_ms") is not None]
    completed = [
        s["completed_at_epoch_ms"] for s in steps if s.get("completed_at_epoch_ms") is not None
    ]
    if not started or not completed:
        return 0
    return max(0, (max(completed) - min(started)) - sum(timings_ms.values()))
