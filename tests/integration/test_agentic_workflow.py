import pytest
from tests.fakes import calls

from glossator.answer import NO_CONTEXT_ANSWER, SHORT_ANSWER_NOTE
from glossator.domain import chunk_id, section_id
from glossator.errors import LLMOutputError
from glossator.strategies.base import AskRequest
from glossator.workflows.ask import ask_wf

pytestmark = pytest.mark.integration


@pytest.fixture
def sid(indexed_gdpr):
    return lambda key: section_id(indexed_gdpr, key)


@pytest.fixture
def cid(sid):
    return lambda key: chunk_id(sid(key), "plain", 0)


def test_agent_searches_reads_and_answers(dbos_runtime, indexed_gdpr, scripted_chat, sid, cid):
    scripted_chat.responses = [
        calls(("search", {"query": "liceità del trattamento"})),
        calls(("read_section", {"section_id": str(sid("art-6"))})),
        calls(
            (
                "answer",
                {
                    "text": "Serve una base giuridica.",
                    "citations": [str(cid("art-6/par-1")), "invented"],
                },
            )
        ),
    ]
    r = ask_wf(AskRequest(question="Quando è lecito?", corpus_id="gdpr", strategy="agentic"))
    assert [c.chunk_id for c in r.citations] == [str(cid("art-6/par-1"))]
    assert r.dropped_citations == ["invented"] and r.steps == 3 and not r.budget_exhausted
    assert "follow_reference" in [t.name for t in scripted_chat.received_tools[0]]
    assert set(r.timings_ms) == {"llm", "tools"}


def test_step_budget_finalizes_with_seen_chunks(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [calls(("search", {"query": "consenso"}))] * 2 + [
        {"answer": "Parziale.", "citations": []}
    ]
    r = ask_wf(AskRequest(question="consenso?", corpus_id="gdpr", strategy="agentic", max_steps=2))
    assert r.budget_exhausted and r.steps == 2 and r.answer == "Parziale."
    assert "[" in scripted_chat.received[-1][-1]["content"]


def test_token_budget_stops_the_loop(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [
        {
            **calls(("search", {"query": "consenso"})),
            "usage": {"prompt_tokens": 1500, "completion_tokens": 10},
        },
        {"answer": "Parziale.", "citations": []},
    ]
    r = ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic", max_tokens=1000))
    assert r.budget_exhausted and r.steps == 1


def test_budget_with_nothing_seen_skips_llm(dbos_runtime, empty_corpus_it, scripted_chat):
    scripted_chat.responses = [calls(("search", {"query": "x"}))]
    r = ask_wf(AskRequest(question="x", corpus_id="vuoto", strategy="agentic", max_steps=1))
    assert r.answer == NO_CONTEXT_ANSWER["it"] and scripted_chat.calls == 1
    assert r.budget_exhausted


def test_tool_errors_are_fed_back(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [
        calls(("read_section", {"section_id": "art-6"}), ("delete_all", {})),
        calls(("answer", {"text": "ok", "citations": []})),
    ]
    r = ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic"))
    tool_msgs = [m for m in scripted_chat.received[1] if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and all(m["content"].startswith("error: ") for m in tool_msgs)
    assert r.answer == "ok"


def test_plain_text_twice_fails_naming_tool_calling(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [{"content": "Ecco la risposta"}, {"content": "Ancora testo"}]
    with pytest.raises(LLMOutputError, match="tool calling"):
        ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic"))


def test_invalid_answer_with_search_runs_search_and_continues(
    dbos_runtime, indexed_gdpr, scripted_chat
):
    scripted_chat.responses = [
        calls(("search", {"query": "consenso"}), ("answer", {"citations": []})),
        calls(("answer", {"text": "ok", "citations": []})),
    ]
    r = ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic"))
    tool_msgs = [m for m in scripted_chat.received[1] if m["role"] == "tool"]
    assert len(tool_msgs) == 2
    assert tool_msgs[0]["content"].startswith("Found ")
    assert tool_msgs[1]["content"].startswith("error: answer needs")
    assert r.answer == "ok" and r.steps == 2 and r.retrieved


def test_valid_answer_skips_other_calls_in_the_turn(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [
        calls(("search", {"query": "consenso"}), ("answer", {"text": "ok", "citations": []}))
    ]
    r = ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic"))
    assert scripted_chat.calls == 1 and r.steps == 1 and r.retrieved == []


def test_nudge_resets_after_a_tool_turn(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [
        {"content": "thinking"},
        calls(("search", {"query": "consenso"})),
        {"content": "more thinking"},
        calls(("answer", {"text": "ok", "citations": []})),
    ]
    r = ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic"))
    assert r.answer == "ok" and r.steps == 4


def test_every_invalid_answer_call_gets_a_tool_message(dbos_runtime, indexed_gdpr, scripted_chat):
    scripted_chat.responses = [
        calls(("answer", {"citations": []}), ("answer", {"text": ""})),
        calls(("answer", {"text": "ok", "citations": []})),
    ]
    ask_wf(AskRequest(question="q", corpus_id="gdpr", strategy="agentic"))
    tool_msgs = [m for m in scripted_chat.received[1] if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and all("answer needs" in m["content"] for m in tool_msgs)


def test_short_format_reaches_the_agent_and_finalize_prompts(
    dbos_runtime, indexed_gdpr, scripted_chat
):
    scripted_chat.responses = [calls(("search", {"query": "consenso"}))] * 2 + [
        {"answer": "Parziale.", "citations": []}
    ]
    ask_wf(
        AskRequest(
            question="consenso?",
            corpus_id="gdpr",
            strategy="agentic",
            max_steps=2,
            answer_format="short",
        )
    )
    assert SHORT_ANSWER_NOTE in scripted_chat.received[0][0]["content"]
    assert SHORT_ANSWER_NOTE in scripted_chat.received[-1][-1]["content"]


def test_citing_a_read_article_by_section_id_cites_its_shown_chunks(
    dbos_runtime, indexed_gdpr, scripted_chat, sid, cid
):
    article = str(sid("art-6"))
    scripted_chat.responses = [
        calls(("read_section", {"section_id": article})),
        calls(("answer", {"text": "Serve una base giuridica.", "citations": [article]})),
    ]
    r = ask_wf(AskRequest(question="Quando è lecito?", corpus_id="gdpr", strategy="agentic"))
    assert str(cid("art-6/par-1")) in [c.chunk_id for c in r.citations]
    assert r.dropped_citations == []


def test_citing_a_section_only_listed_by_follow_reference_is_dropped(
    dbos_runtime, indexed_gdpr, scripted_chat, sid
):
    scripted_chat.responses = [
        calls(("search", {"query": "liceità del trattamento"})),
        calls(("answer", {"text": "x", "citations": [str(sid("art-9"))]})),
    ]
    r = ask_wf(AskRequest(question="Quando è lecito?", corpus_id="gdpr", strategy="agentic"))
    assert r.citations == [] and r.dropped_citations == [str(sid("art-9"))]


def test_seeded_agent_can_cite_seed_chunks_without_searching(
    dbos_runtime, conn, indexed_gdpr, scripted_chat, cid
):
    from glossator.domain import Corpus, ScoredChunk
    from glossator.store.repository import chunks_by_ids
    from glossator.workflows.agentic import run_agentic

    seed_id = str(cid("art-6/par-1"))
    seed = [ScoredChunk(chunk=c, score=0.9) for c in chunks_by_ids(conn, [seed_id])]
    scripted_chat.responses = [
        calls(("answer", {"text": "Serve una base giuridica.", "citations": [seed_id]}))
    ]
    corpus = Corpus(id="gdpr", name="gdpr", language="it")
    req = AskRequest(question="Quando?", corpus_id="gdpr", strategy="agentic")
    r = run_agentic(req, corpus, "run", seed=seed)
    assert [c.chunk_id for c in r.citations] == [seed_id] and r.steps == 1
    assert seed_id in scripted_chat.received[0][1]["content"]
    assert [cid for cid, _ in r.retrieved] == [seed_id]
