import threading
from uuid import uuid4

import pytest
from dbos import DBOS, SetWorkflowID
from tests.fakes import calls

from glossator.domain import Corpus
from glossator.errors import NotFoundError
from glossator.runs import follow_run, get_run, list_runs, open_client
from glossator.store.repository import upsert_corpus
from glossator.strategies.base import AskRequest
from glossator.workflows.ask import ask_wf
from glossator.workflows.ingest import ingest_document_wf
from glossator.workflows.runtime import eval_queue

pytestmark = pytest.mark.integration


def test_get_run_shows_agent_trace(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [
        calls(("search", {"query": "consenso"})),
        calls(("answer", {"text": "x", "citations": []})),
    ]
    r = ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic"))
    run = get_run(DBOS, r.run_id)
    assert run.status == "SUCCESS" and run.request.question == "q" and run.result.answer == "x"
    assert [s.name for s in run.steps] == [
        "corpus_step",
        "capabilities_step",
        "agent_turn_step",
        "tool_step",
        "agent_turn_step",
    ]
    assert 'search(query="consenso"' in run.steps[2].summary and run.steps[2].usage.calls == 1
    assert run.steps[3].summary.startswith("search: Found")
    assert run.steps[0].summary == "corpus gdpr (it)"
    assert run.steps[1].summary.startswith("tools: search, read_section")
    run.model_dump(mode="json")  # everything is JSON-serializable


def test_get_run_plain_strategy(dbos_runtime, indexed_gdpr):
    r = ask_wf(AskRequest(question="consenso", corpus_id="gdpr"))
    run = get_run(DBOS, r.run_id)
    assert [s.name for s in run.steps] == ["corpus_step", "retrieve_step", "generate_step"]
    assert run.steps[1].summary.startswith("retrieved ")
    assert run.steps[2].summary.endswith("citations")
    assert run.steps[1].latency_ms is not None
    run.model_dump(mode="json")


def test_client_reader_sees_the_same_run(dbos_runtime, pg_url, indexed_gdpr):
    r = ask_wf(AskRequest(question="consenso", corpus_id="gdpr"))
    with open_client(dbos_runtime) as client:
        assert [s.name for s in get_run(client, r.run_id).steps] == [
            s.name for s in get_run(DBOS, r.run_id).steps
        ]


def test_list_runs_newest_first(dbos_runtime, indexed_gdpr):
    a = ask_wf(AskRequest(question="uno", corpus_id="gdpr")).run_id
    b = ask_wf(AskRequest(question="due", corpus_id="gdpr")).run_id
    runs = list_runs(DBOS, limit=5)
    ids = [r.run_id for r in runs]
    assert ids.index(b) < ids.index(a)
    assert runs[ids.index(a)].question == "uno" and runs[ids.index(a)].corpus_id == "gdpr"


def test_unknown_or_non_ask_id_is_not_found(dbos_runtime, conn, gdpr_fixture_source):
    upsert_corpus(conn, Corpus(id="gdpr", name="GDPR", language="it"))
    with SetWorkflowID(ingest_id := str(uuid4())):
        ingest_document_wf("gdpr", gdpr_fixture_source)
    for rid in ("nope", ingest_id):
        with pytest.raises(NotFoundError):
            get_run(DBOS, rid)
        with pytest.raises(NotFoundError):
            next(follow_run(DBOS, rid))


def test_failed_run_reports_error_and_follow_terminates(dbos_runtime, indexed_gdpr):
    with SetWorkflowID(rid := str(uuid4())):
        with pytest.raises(NotFoundError):
            ask_wf(AskRequest(question="q", corpus_id="missing"))
    run = get_run(DBOS, rid)
    assert run.status == "ERROR" and run.result is None and run.error
    assert [s.name for s in run.steps] == ["corpus_step"] and not run.steps[0].ok
    assert [s.name for s in follow_run(DBOS, rid, poll_s=0.01)] == ["corpus_step"]


def test_follow_run_streams_while_pending(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.gate = threading.Event()
    scripted_chat.responses = [calls(("answer", {"text": "x", "citations": []}))]
    handle = DBOS.start_workflow(
        ask_wf, AskRequest(question="q", corpus_id="gdpr", strategy="agentic")
    )
    seen = []
    for step in follow_run(DBOS, handle.workflow_id, poll_s=0.05):
        seen.append(step.name)
        if step.name == "capabilities_step":
            assert get_run(DBOS, handle.workflow_id).status == "PENDING"
            scripted_chat.gate.set()
    assert seen == ["corpus_step", "capabilities_step", "agent_turn_step"]


def test_get_run_describes_rerank_step(dbos_runtime, indexed_gdpr):
    r = ask_wf(AskRequest(question="consenso", corpus_id="gdpr", strategy="hybrid+rerank", top_k=2))
    step = next(s for s in get_run(DBOS, r.run_id).steps if s.name == "rerank_step")
    assert step.summary == "reranked to 2 chunks" and step.latency_ms is not None
    assert len(step.detail["chunks"]) == 2


def test_get_run_describes_route_steps(dbos_runtime, indexed_gdpr, scripted_router):
    scripted_router.decisions = [
        {"route": "answer", "reason": "basta l'art. 6", "usage": {"prompt_tokens": 9, "calls": 1}}
    ]
    r = ask_wf(AskRequest(question="consenso", corpus_id="gdpr", strategy="auto"))
    run = get_run(DBOS, r.run_id)
    assert [s.name for s in run.steps] == [
        "corpus_step",
        "retrieve_step",
        "route_signals_step",
        "route_step",
        "generate_step",
    ]
    assert (
        run.steps[2].summary.startswith("signals: ")
        and "uncovered references" in run.steps[2].summary
    )
    assert run.steps[3].summary == "route → answer: basta l'art. 6"
    assert run.steps[3].usage.prompt_tokens == 9 and run.steps[3].latency_ms is not None
    assert run.result.route.route == "answer"
    run.model_dump(mode="json")


def test_list_runs_can_exclude_eval_runs(dbos_runtime, pg_url, indexed_gdpr):
    mine = [ask_wf(AskRequest(question=f"q{i}", corpus_id="gdpr")).run_id for i in range(2)]
    evals = []
    for i in range(3):  # newer than `mine`: without the filter they fill the page
        rid = f"evx-{uuid4().hex[:6]}:q{i}:hybrid:plain"
        with SetWorkflowID(rid):
            eval_queue().enqueue(ask_wf, AskRequest(question=f"e{i}", corpus_id="gdpr"))
        DBOS.retrieve_workflow(rid).get_result()
        evals.append(rid)
    assert [r.run_id for r in list_runs(DBOS, limit=2)] == evals[::-1][:2]
    assert [r.run_id for r in list_runs(DBOS, limit=2, exclude_eval=True)] == mine[::-1]
    with open_client(dbos_runtime) as client:  # the read-only reader must carry queue_name too
        assert [r.run_id for r in list_runs(client, limit=2)] == evals[::-1][:2]
        assert [r.run_id for r in list_runs(client, limit=2, exclude_eval=True)] == mine[::-1]


def test_get_run_describes_long_context_steps(dbos_runtime, indexed_gdpr):
    r = ask_wf(AskRequest(question="consenso", corpus_id="gdpr", strategy="long-context"))
    steps = get_run(DBOS, r.run_id).steps
    assert [s.name for s in steps] == ["corpus_step", "context_step", "long_answer_step"]
    context, answer = steps[1], steps[2]
    n = len(r.retrieved)
    assert context.detail["chunks"] == n and context.detail["estimated_tokens"] > 0
    assert context.summary == f"context: {n} chunks, ~{context.detail['estimated_tokens']} tokens"
    assert context.latency_ms is not None
    assert answer.summary == f"answer with {len(r.citations)} citations"
    assert answer.usage is not None and answer.detail["answer"] == r.answer
