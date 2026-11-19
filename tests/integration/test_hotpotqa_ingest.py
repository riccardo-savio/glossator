import shutil
from pathlib import Path

import pytest

from kiwi.domain import Corpus
from kiwi.sources.hotpotqa import cache_path
from kiwi.store.repository import upsert_corpus
from kiwi.workflows.agentic import capabilities_step
from kiwi.workflows.ingest import ingest_corpus_wf

FIXTURE = Path(__file__).parents[1] / "fixtures" / "hotpotqa" / "rows.jsonl"

pytestmark = pytest.mark.integration


def test_hotpotqa_ingest_from_cache(dbos_runtime, conn, data_dir, httpx_mock):
    target = cache_path(data_dir, 3)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURE, target)
    upsert_corpus(conn, Corpus(id="hotpot", name="HotpotQA", language="en"))
    [report] = ingest_corpus_wf("hotpot", ["hotpotqa:3"])
    assert report.refs == 0
    assert report.sections == report.chunks == 4
    assert conn.execute("select count(*) from sections where kind = 'passage'").fetchone()[0] == 4
    assert "follow_reference" not in capabilities_step("hotpot")
    assert httpx_mock.get_requests() == []
