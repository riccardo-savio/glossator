import shutil
from pathlib import Path

import pytest

from glossator.domain import Corpus
from glossator.sources.hotpotqa import cache_path
from glossator.store.repository import upsert_corpus
from glossator.workflows.agentic import capabilities_step
from glossator.workflows.ingest import ingest_corpus_wf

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


def test_hotpotqa_benchmark_end_to_end(dbos_runtime, conn, data_dir):
    from glossator.eval.datasets import load_dataset, validate_dataset
    from glossator.eval.store import load_results
    from glossator.eval.workflow import EvalConfig, EvalSummary, eval_wf

    target = cache_path(data_dir, 3)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURE, target)
    upsert_corpus(conn, Corpus(id="hotpot-e2e", name="HotpotQA", language="en"))
    ingest_corpus_wf("hotpot-e2e", ["hotpotqa:3"])

    dataset = load_dataset("hotpotqa:3", "hotpot-e2e", data_dir)
    validate_dataset(conn, dataset)  # the parser's section keys match the dataset's gold keys
    cfg = EvalConfig(
        eval_id="hp-e2e",
        dataset=dataset.name,
        kind=dataset.kind,
        strategies=["dense"],
        profiles=["plain"],
    )
    assert eval_wf(cfg, dataset.items) == EvalSummary(
        eval_id="hp-e2e", runs=len(dataset.items), failed=0
    )
    rows = load_results(conn, ["hp-e2e"])
    assert len(rows) == len(dataset.items)
    assert all(r.ok and r.exact_match is not None and r.f1 is not None for r in rows)
    assert all(r.support_recall is not None for r in rows)
    assert all(r.correct is None and r.faithful is None for r in rows)  # no judge on benchmarks


def test_route_signals_on_a_corpus_without_references(dbos_runtime, conn, data_dir):
    """Review Focus 1: passages with no cross-references give no uncovered ones, no error."""
    from glossator.workflows.ask import route_signals_step

    target = cache_path(data_dir, 3)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURE, target)
    upsert_corpus(conn, Corpus(id="hotpot-sig", name="HotpotQA", language="en"))
    ingest_corpus_wf("hotpot-sig", ["hotpotqa:3"])
    from glossator.store.repository import chunks_by_ids
    from glossator.strategies.base import ScoredChunk

    ids = [
        str(r[0])
        for r in conn.execute(
            "select c.id from chunks c join sections s on s.id = c.section_id"
            " join documents d on d.id = s.document_id where d.corpus_id = 'hotpot-sig'"
        ).fetchall()
    ]
    chunks = [ScoredChunk(chunk=c, score=1.0) for c in chunks_by_ids(conn, ids)]
    assert len(chunks) == 4
    signals = route_signals_step(chunks)
    assert signals.uncovered == []
    assert len(signals.headings) == len(signals.excerpts) == 4
