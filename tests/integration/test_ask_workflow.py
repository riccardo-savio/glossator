import pytest
from tests.fakes import HashEmbedder, OverlapReranker, set_chat_override

from glossator.answer import NO_CONTEXT_ANSWER
from glossator.domain import Corpus
from glossator.errors import LLMOutputError, NotFoundError
from glossator.inference.rerank import rerank_chunks
from glossator.strategies.base import AskRequest, get_strategy
from glossator.workflows.ask import ask_wf

pytestmark = pytest.mark.integration

QUESTION = "Quando il trattamento è lecito?"


def _retrieved_ids(conn) -> list[str]:
    chunks, _ = get_strategy("hybrid").retrieve(
        conn,
        AskRequest(question=QUESTION, corpus_id="gdpr"),
        Corpus(id="gdpr", name="gdpr", language="it"),
        HashEmbedder(8),
    )
    return [str(sc.chunk.id) for sc in chunks]


def test_ask_returns_verified_citations(dbos_runtime, conn, indexed_gdpr, scripted_chat):
    cited = _retrieved_ids(conn)[0]
    scripted_chat.responses = [
        {"answer": "Serve una base giuridica.", "citations": [cited, "invented"]}
    ]
    r = ask_wf(AskRequest(question=QUESTION, corpus_id="gdpr"))
    assert cited in [chunk_id for chunk_id, _ in r.retrieved]
    assert [c.chunk_id for c in r.citations] == [cited]
    assert r.dropped_citations == ["invented"]
    assert r.answer == "Serve una base giuridica."
    assert set(r.timings_ms) == {"retrieve", "generate"} and r.usage.calls == 2
    assert r.run_id
    # the prompt carries every retrieved block
    user = scripted_chat.received[0][1]["content"]
    assert all(f"[{chunk_id}]" in user for chunk_id, _ in r.retrieved)


def test_ask_on_empty_corpus_skips_llm(dbos_runtime, empty_corpus_it, scripted_chat):
    r = ask_wf(AskRequest(question="qualsiasi", corpus_id="vuoto"))
    assert r.answer == NO_CONTEXT_ANSWER["it"] and r.citations == [] and scripted_chat.calls == 0
    assert r.retrieved == [] and set(r.timings_ms) == {"retrieve"}
    assert r.usage.calls == 1  # the question embedding only


def test_ask_unknown_corpus_raises(dbos_runtime):
    with pytest.raises(NotFoundError):
        ask_wf(AskRequest(question="x", corpus_id="nope"))


def test_ask_llm_output_error_propagates(dbos_runtime, conn, indexed_gdpr, scripted_chat):
    class BrokenChat:
        def complete_json(self, messages, schema):
            raise LLMOutputError("not valid JSON after retry")

    set_chat_override(BrokenChat())
    with pytest.raises(LLMOutputError):
        ask_wf(AskRequest(question=QUESTION, corpus_id="gdpr"))


def test_hybrid_rerank_returns_top_k_in_reranker_order(
    dbos_runtime, conn, indexed_gdpr, scripted_chat
):
    from dbos import DBOS

    from glossator.runs import get_run

    scripted_chat.responses = [{"answer": "ok", "citations": []}]
    req = AskRequest(question=QUESTION, corpus_id="gdpr", strategy="hybrid+rerank", top_k=3)
    result = ask_wf(req)
    assert len(result.retrieved) == 3
    assert set(result.timings_ms) == {"retrieve", "rerank", "generate"}
    # order and scores come from the reranker, not from the hybrid RRF ranking
    candidates, _ = get_strategy("hybrid+rerank").retrieve(
        conn, req, Corpus(id="gdpr", name="gdpr", language="it"), HashEmbedder(8)
    )
    expected = rerank_chunks(OverlapReranker(), QUESTION, candidates, 3)
    assert result.retrieved == [(str(sc.chunk.id), sc.score) for sc in expected]
    scores = [s for _, s in result.retrieved]
    assert scores == sorted(scores, reverse=True)
    plain_top = [str(sc.chunk.id) for sc in candidates[:3]]
    assert [i for i, _ in result.retrieved] != plain_top
    run = get_run(DBOS, result.run_id)
    assert [s.name for s in run.steps] == [
        "corpus_step",
        "retrieve_step",
        "rerank_step",
        "generate_step",
    ]
    assert run.steps[2].summary == "reranked to 3 chunks"


def test_hybrid_rerank_on_empty_corpus_skips_rerank(dbos_runtime, empty_corpus_it, scripted_chat):
    r = ask_wf(AskRequest(question="x", corpus_id="vuoto", strategy="hybrid+rerank"))
    assert r.answer == NO_CONTEXT_ANSWER["it"] and "rerank" not in r.timings_ms


def _auto(**kw) -> AskRequest:
    return AskRequest(question=QUESTION, corpus_id="gdpr", strategy="auto", **kw)


def test_auto_answer_branch_matches_hybrid(
    dbos_runtime, conn, indexed_gdpr, scripted_chat, scripted_router
):
    cited = _retrieved_ids(conn)[0]
    scripted_router.decisions = [{"route": "answer", "reason": "basta l'art. 6"}]
    scripted_chat.responses = [{"answer": "Serve una base giuridica.", "citations": [cited]}] * 2
    hybrid = ask_wf(AskRequest(question=QUESTION, corpus_id="gdpr"))
    auto = ask_wf(_auto())
    assert auto.answer == hybrid.answer and auto.retrieved == hybrid.retrieved
    assert auto.route is not None and auto.route.route == "answer"
    assert auto.route.reason == "basta l'art. 6"
    assert auto.route.router == "tests.fakes:fake_router_factory"
    question, signals, language = scripted_router.received[0]
    assert question == QUESTION and language == "it"
    assert len(signals.headings) == len(auto.retrieved)


def test_auto_router_usage_and_latency_counted(
    dbos_runtime, conn, indexed_gdpr, scripted_chat, scripted_router
):
    scripted_router.decisions = [
        {"route": "answer", "reason": "ok", "usage": {"prompt_tokens": 7, "calls": 1}}
    ]
    scripted_chat.responses = [{"answer": "x", "citations": []}]
    r = ask_wf(_auto())
    assert r.usage.calls == 3  # embedding + router + generation
    assert set(r.timings_ms) == {"retrieve", "route", "generate"}
    assert r.route.usage.prompt_tokens == 7


def test_auto_agent_branch_is_seeded(
    dbos_runtime, conn, indexed_gdpr, scripted_chat, scripted_router
):
    from tests.fakes import calls

    seeded = _retrieved_ids(conn)[0]
    scripted_router.decisions = [{"route": "agent", "reason": "manca un articolo"}]
    scripted_chat.responses = [calls(("answer", {"text": "Risposta.", "citations": [seeded]}))]
    r = ask_wf(_auto())
    assert r.route.route == "agent" and r.steps == 1
    assert [c.chunk_id for c in r.citations] == [seeded]
    assert seeded in scripted_chat.received[0][1]["content"]


def test_auto_no_results_skips_router(
    dbos_runtime, empty_corpus_it, scripted_chat, scripted_router
):
    from tests.fakes import calls

    scripted_chat.responses = [calls(("answer", {"text": "Non trovato.", "citations": []}))]
    r = ask_wf(AskRequest(question=QUESTION, corpus_id="vuoto", strategy="auto"))
    assert scripted_router.received == []
    assert r.route.route == "agent" and r.route.reason == "no results"
    assert r.answer == "Non trovato." and r.steps == 1
    assert "Results of a first search" not in scripted_chat.received[0][1]["content"]


@pytest.mark.parametrize(
    ("raised", "prefix"),
    [
        ("RAISE_INFERENCE", "router unavailable: InferenceError"),
        ("RAISE_OUTPUT", "router output unusable"),
    ],
)
def test_auto_router_failure_goes_to_agent(
    dbos_runtime, conn, indexed_gdpr, scripted_chat, scripted_router, raised, prefix
):
    from tests.fakes import calls

    scripted_router.decisions = [{"route": "answer", "reason": raised}]
    scripted_chat.responses = [calls(("answer", {"text": "Risposta.", "citations": []}))]
    r = ask_wf(_auto())
    assert r.route.route == "agent" and r.route.reason.startswith(prefix)
    assert r.route.router == "tests.fakes:fake_router_factory"


def test_auto_router_sees_excerpts(
    dbos_runtime, conn, indexed_gdpr, scripted_chat, scripted_router
):
    from glossator.routing import EXCERPT_CHARS

    scripted_router.decisions = [{"route": "answer", "reason": "ok"}]
    scripted_chat.responses = [{"answer": "x", "citations": []}]
    r = ask_wf(_auto())
    _, signals, _ = scripted_router.received[0]
    assert len(signals.excerpts) == len(signals.headings) == len(r.retrieved)
    assert all(0 < len(e) <= EXCERPT_CHARS for e in signals.excerpts)


def _gdpr_plain_chunks(conn):
    from glossator.store.repository import corpus_chunks_in_order

    return corpus_chunks_in_order(conn, "gdpr", "plain")


def test_long_context_sends_the_whole_corpus_once(dbos_runtime, conn, indexed_gdpr, scripted_chat):
    chunks = _gdpr_plain_chunks(conn)
    cited, section = str(chunks[0].id), str(chunks[-1].section_id)
    scripted_chat.responses = [
        {"answer": "Serve una base giuridica.", "citations": [cited, section, "invented"]}
    ]
    r = ask_wf(AskRequest(question=QUESTION, corpus_id="gdpr", strategy="long-context"))
    assert scripted_chat.calls == 1
    user = scripted_chat.received[0][1]["content"]
    assert all(f"[{c.id}]" in user for c in chunks)
    assert user.endswith(f"Question: {QUESTION}")
    assert r.retrieved == [(str(c.id), 0.0) for c in chunks]
    assert set(r.timings_ms) == {"context", "generate"}
    valid = [c.chunk_id for c in r.citations]
    assert valid[0] == cited
    assert {str(c.id) for c in chunks if str(c.section_id) == section} <= set(valid)
    assert r.dropped_citations == ["invented"]
    assert r.answer == "Serve una base giuridica." and r.usage.calls == 1


def test_long_context_over_the_limit_fails_before_the_model(
    dbos_runtime, indexed_gdpr, scripted_chat, monkeypatch
):
    from glossator.errors import ConfigError
    from glossator.workflows import runtime

    monkeypatch.setattr(
        runtime, "_settings", dbos_runtime.model_copy(update={"long_context_max_tokens": 10})
    )
    with pytest.raises(ConfigError) as err:
        ask_wf(AskRequest(question=QUESTION, corpus_id="gdpr", strategy="long-context"))
    assert "gdpr" in str(err.value) and "LONG_CONTEXT_MAX_TOKENS" in str(err.value)
    assert scripted_chat.calls == 0


def test_long_context_on_empty_corpus_skips_llm(dbos_runtime, empty_corpus_it, scripted_chat):
    r = ask_wf(AskRequest(question="x", corpus_id="vuoto", strategy="long-context"))
    assert r.answer == NO_CONTEXT_ANSWER["it"] and r.citations == [] and r.retrieved == []
    assert scripted_chat.calls == 0


def test_long_context_checkpoints_hold_no_text(dbos_runtime, indexed_gdpr, scripted_chat):
    from dbos import DBOS

    scripted_chat.responses = [{"answer": "ok", "citations": []}]
    r = ask_wf(AskRequest(question=QUESTION, corpus_id="gdpr", strategy="long-context"))
    steps = DBOS.list_workflow_steps(r.run_id, load_output=True)
    assert [s["function_name"].rsplit(".", 1)[-1] for s in steps] == [
        "corpus_step",
        "context_step",
        "long_answer_step",
    ]
    refs, estimate, _ = steps[1]["output"]
    assert refs and estimate > 0
    assert all(set(ref.model_dump()) == {"chunk_id", "section_id", "heading"} for ref in refs)
