import pytest

from kiwi.answer import NO_CONTEXT_ANSWER
from kiwi.domain import chunk_id, section_id
from kiwi.errors import LLMOutputError
from kiwi.strategies.base import AskRequest
from kiwi.workflows.ask import ask_wf

pytestmark = pytest.mark.integration


def calls(*pairs):
    return {
        "content": None,
        "tool_calls": [{"name": n, "arguments": a} for n, a in pairs],
    }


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
