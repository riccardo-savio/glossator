"""Evaluation datasets: HotpotQA benchmark items and hand-reviewed JSONL question sets.

An item names its gold sections by key; a retrieved section counts as gold when it is the
gold section or one of its descendants (``gold_matches``).
"""

import hashlib
import json
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel, Field, ValidationError

from glossator.errors import ConfigError
from glossator.parsing.hotpotqa import passage_key
from glossator.sources.hotpotqa import fetch_hotpotqa
from glossator.store.repository import corpus_has_source, get_corpus
from glossator.store.sections import section_keys

DatasetKind = Literal["benchmark", "judged"]
_MAX_REPORTED_MISSING = 5


class EvalItem(BaseModel):
    id: str
    corpus_id: str
    question: str
    reference_answer: str
    gold_section_keys: list[str] = Field(min_length=1)
    tags: list[str] = []


class EvalDataset(BaseModel):
    name: str
    kind: DatasetKind
    items: list[EvalItem]


def items_digest(items: list[EvalItem]) -> str:
    """SHA-256 of the items' JSON, in dataset order: tells whether two evals ask the same."""
    payload = json.dumps([i.model_dump() for i in items], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def gold_matches(gold_key: str, section_key: str) -> bool:
    """True if ``section_key`` is the gold section or lies under it."""
    return section_key == gold_key or section_key.startswith(gold_key + "/")


def _hotpotqa(spec: str, corpus_id: str | None, data_dir: Path) -> EvalDataset:
    if corpus_id is None:
        raise ConfigError(f"{spec}: a corpus is required (the one the passages were ingested into)")
    _, _, count = spec.partition(":")
    try:
        n = int(count)
    except ValueError:
        raise ConfigError(f"invalid dataset {spec!r}: expected hotpotqa:<n>") from None
    items: list[EvalItem] = []
    for number, line in enumerate(fetch_hotpotqa(n, data_dir).splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
            items.append(
                EvalItem(
                    id=row["id"],
                    corpus_id=corpus_id,
                    question=row["question"],
                    reference_answer=row["answer"],
                    gold_section_keys=[passage_key(t) for t in titles],
                    tags=[row["type"]],
                )
            )
        except (ValueError, KeyError, TypeError, ValidationError) as exc:
            raise ConfigError(f"{spec}: line {number} is not a valid HotpotQA row: {exc}") from exc
    return _checked(EvalDataset(name=spec, kind="benchmark", items=items), spec)


def _jsonl(spec: str, path: Path, corpus_id: str | None) -> EvalDataset:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read dataset {path}: {exc}") from exc
    items: list[EvalItem] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(EvalItem.model_validate_json(line))
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise ConfigError(f"{path}: line {number} is not a valid item: {problems}") from exc
    if corpus_id is not None:
        items = [i for i in items if i.corpus_id == corpus_id]
    return _checked(EvalDataset(name=path.stem, kind="judged", items=items), spec)


def _checked(dataset: EvalDataset, spec: str) -> EvalDataset:
    seen: set[str] = set()
    for item in dataset.items:
        if item.id in seen:
            raise ConfigError(f"{spec}: duplicate item id {item.id!r}")
        seen.add(item.id)
    if not dataset.items:
        raise ConfigError(f"{spec}: no items (after filtering by corpus)")
    return dataset


def load_dataset(spec: str, corpus_id: str | None, data_dir: Path) -> EvalDataset:
    """Load ``hotpotqa:<n>`` (needs ``corpus_id``) or ``file:<path>`` (JSONL of EvalItem)."""
    scheme, _, rest = spec.partition(":")
    if scheme == "hotpotqa":
        return _hotpotqa(spec, corpus_id, data_dir)
    if scheme == "file" and rest:
        return _jsonl(spec, Path(rest), corpus_id)
    raise ConfigError(f"unknown dataset {spec!r}: expected 'hotpotqa:<n>' or 'file:<path>'")


def validate_dataset(conn: psycopg.Connection, dataset: EvalDataset) -> None:
    """Check that every corpus exists and every gold key matches a section of its corpus."""
    if dataset.kind == "benchmark" and dataset.name.startswith("hotpotqa:"):
        for corpus in dict.fromkeys(i.corpus_id for i in dataset.items):
            get_corpus(conn, corpus)  # NotFoundError
            if not corpus_has_source(conn, corpus, dataset.name):
                raise ConfigError(
                    f"corpus {corpus!r} has no document from source {dataset.name!r}: "
                    f"run glossator ingest {corpus} {dataset.name}"
                )
    keys: dict[str, set[str]] = {}
    for item in dataset.items:
        if item.corpus_id not in keys:
            get_corpus(conn, item.corpus_id)  # NotFoundError
            keys[item.corpus_id] = section_keys(conn, item.corpus_id)
    missing = [
        f"{item.id}: {gold}"
        for item in dataset.items
        for gold in item.gold_section_keys
        if not any(gold_matches(gold, k) for k in keys[item.corpus_id])
    ]
    if missing:
        shown = ", ".join(missing[:_MAX_REPORTED_MISSING])
        more = len(missing) - _MAX_REPORTED_MISSING
        raise ConfigError(
            f"{len(missing)} gold section(s) not found in the corpus: {shown}"
            + (f" (and {more} more)" if more > 0 else "")
            + "; was the corpus indexed with the same source (and the same n for hotpotqa)?"
        )
