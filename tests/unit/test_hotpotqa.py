import json
from pathlib import Path

import pytest

from glossator.errors import SourceError
from glossator.parsing.hotpotqa import parse_hotpotqa, passage_key
from glossator.sources.hotpotqa import ROWS_URL, cache_path, fetch_hotpotqa
from glossator.sources.registry import fetch_raw, has_legal_refs, parse_raw

FIXTURE = Path(__file__).parents[1] / "fixtures" / "hotpotqa" / "rows.jsonl"
PARAMS = {"dataset": "hotpotqa/hotpot_qa", "config": "distractor", "split": "validation"}


def rows(n: int) -> list[dict]:
    row = json.loads(FIXTURE.read_text().splitlines()[0])
    return [{"row_idx": i, "row": {**row, "id": f"r{i}"}} for i in range(n)]


def test_parse_dedupes_titles_and_keys_are_stable():
    doc = parse_hotpotqa(FIXTURE.read_text())
    titles = [s.heading for s in doc.sections]
    assert titles == ["Ada Lovelace", "Charles Babbage", "London", "Paris"]
    assert all(s.kind == "passage" and s.parent_key is None for s in doc.sections)
    assert doc.sections[0].key == passage_key("Ada Lovelace")
    assert [s.ordinal for s in doc.sections] == [0, 1, 2, 3]
    assert doc.sections[3].text == "Paris is the capital of France."
    assert doc.title == "HotpotQA distractor validation (3 questions)"


def test_parse_rejects_bad_lines():
    with pytest.raises(SourceError, match="line 2"):
        parse_hotpotqa('{"context": {"title": [], "sentences": []}}\nnot json\n')
    with pytest.raises(SourceError, match="line 1"):
        parse_hotpotqa('{"question": "q"}\n')


def test_fetch_pages_and_caches(httpx_mock, tmp_path):
    httpx_mock.add_response(
        url=f"{ROWS_URL}?dataset=hotpotqa%2Fhotpot_qa&config=distractor&split=validation"
        "&offset=0&length=100",
        json={"rows": rows(100)},
    )
    httpx_mock.add_response(
        url=f"{ROWS_URL}?dataset=hotpotqa%2Fhotpot_qa&config=distractor&split=validation"
        "&offset=100&length=50",
        json={"rows": rows(50)},
    )
    assert len(fetch_hotpotqa(150, tmp_path).splitlines()) == 150
    assert len(fetch_hotpotqa(150, tmp_path).splitlines()) == 150  # cache: no third request
    assert len(httpx_mock.get_requests()) == 2
    assert cache_path(tmp_path, 150).exists()


def test_fetch_failure_is_source_error(httpx_mock, tmp_path):
    httpx_mock.add_response(status_code=503)
    with pytest.raises(SourceError, match="distractor-validation-5.jsonl"):
        fetch_hotpotqa(5, tmp_path)
    assert not cache_path(tmp_path, 5).exists()


@pytest.mark.parametrize("n", [0, 2001])
def test_fetch_rejects_out_of_range(tmp_path, n):
    with pytest.raises(SourceError, match="distractor-validation"):
        fetch_hotpotqa(n, tmp_path)


def test_registry(tmp_path):
    cache = cache_path(tmp_path, 3)
    cache.parent.mkdir(parents=True)
    cache.write_text(FIXTURE.read_text())
    raw = fetch_raw("hotpotqa:3", "en", tmp_path)
    assert len(parse_raw("hotpotqa:3", raw).sections) == 4
    assert not has_legal_refs("hotpotqa:3") and has_legal_refs("eurlex:32016R0679")
    with pytest.raises(SourceError):
        fetch_raw("hotpotqa:abc", "en", tmp_path)
