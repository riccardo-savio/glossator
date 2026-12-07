import json
import shutil
from pathlib import Path

import pytest

from glossator.errors import ConfigError
from glossator.eval.datasets import gold_matches, load_dataset
from glossator.parsing.hotpotqa import passage_key
from glossator.sources.hotpotqa import cache_path

HOTPOT = Path(__file__).parents[1] / "fixtures" / "hotpotqa" / "rows.jsonl"
GDPR_ITEMS = Path(__file__).parents[1] / "fixtures" / "eval" / "gdpr_items.jsonl"


def item(id_: str, corpus: str = "gdpr") -> dict:
    return {
        "id": id_,
        "corpus_id": corpus,
        "question": "q?",
        "reference_answer": "a",
        "gold_section_keys": ["art-6"],
    }


def write(path: Path, rows: list[dict | str]) -> str:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n")
    return f"file:{path}"


def test_load_jsonl_reports_bad_line(tmp_path):
    spec = write(tmp_path / "d.jsonl", [item("a"), '{"id": "b"}'])
    with pytest.raises(ConfigError, match="line 2"):
        load_dataset(spec, None, tmp_path)


def test_load_jsonl_rejects_invalid_json(tmp_path):
    spec = write(tmp_path / "d.jsonl", [item("a"), "not json"])
    with pytest.raises(ConfigError, match="line 2"):
        load_dataset(spec, None, tmp_path)


def test_load_jsonl_rejects_duplicate_ids(tmp_path):
    spec = write(tmp_path / "d.jsonl", [item("a"), item("a")])
    with pytest.raises(ConfigError, match="duplicate"):
        load_dataset(spec, None, tmp_path)


def test_load_jsonl_filters_by_corpus_and_names_after_file(tmp_path):
    spec = write(tmp_path / "eu-law.jsonl", [item("a"), item("b", "other")])
    ds = load_dataset(spec, "other", tmp_path)
    assert ds.name == "eu-law" and ds.kind == "judged"
    assert [i.id for i in ds.items] == ["b"]
    assert len(load_dataset(spec, None, tmp_path).items) == 2


def test_load_jsonl_errors_when_nothing_left(tmp_path):
    spec = write(tmp_path / "d.jsonl", [item("a")])
    with pytest.raises(ConfigError, match="no items"):
        load_dataset(spec, "other", tmp_path)


def test_load_fixture_file():
    ds = load_dataset(f"file:{GDPR_ITEMS}", "gdpr", Path("."))
    assert [i.gold_section_keys for i in ds.items] == [["art-6"], ["art-7"]]


def test_hotpot_items_use_passage_keys(tmp_path):
    path = cache_path(tmp_path, 3)
    path.parent.mkdir(parents=True)
    shutil.copy(HOTPOT, path)
    ds = load_dataset("hotpotqa:3", "hotpot", tmp_path)
    row0 = json.loads(HOTPOT.read_text().splitlines()[0])
    assert ds.kind == "benchmark" and ds.name == "hotpotqa:3" and len(ds.items) == 3
    assert ds.items[0].id == row0["id"]
    assert ds.items[0].reference_answer == row0["answer"]
    assert ds.items[0].tags == [row0["type"]]
    assert ds.items[0].corpus_id == "hotpot"
    assert ds.items[0].gold_section_keys == [
        passage_key(t) for t in dict.fromkeys(row0["supporting_facts"]["title"])
    ]


def test_hotpot_requires_corpus(tmp_path):
    with pytest.raises(ConfigError, match="corpus"):
        load_dataset("hotpotqa:3", None, tmp_path)


def test_unknown_spec(tmp_path):
    with pytest.raises(ConfigError):
        load_dataset("csv:x", None, tmp_path)


def test_gold_matches_respects_hierarchy():
    assert gold_matches("art-6", "art-6") and gold_matches("art-6", "art-6/par-1")
    assert not gold_matches("art-6", "art-60")
