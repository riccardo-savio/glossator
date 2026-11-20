import pytest
from tests.fakes import HashEmbedder, OverlapReranker, set_chat_override

from glossa.answer import NO_CONTEXT_ANSWER
from glossa.domain import Corpus
from glossa.errors import LLMOutputError, NotFoundError
from glossa.inference.rerank import rerank_chunks
from glossa.strategies.base import AskRequest, get_strategy
from glossa.workflows.ask import ask_wf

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

    from glossa.runs import get_run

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
