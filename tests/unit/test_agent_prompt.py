from kiwi.agent.prompt import NUDGE, build_agent_messages
from kiwi.answer import CITATIONS_ONLY_IN_FIELD, build_messages
from kiwi.domain import Corpus

CORPUS = Corpus(id="gdpr", name="GDPR", language="it")


def test_prompt_mentions_corpus_budget_and_question():
    msgs = build_agent_messages(
        "Quando?", CORPUS, ["search", "read_section", "follow_reference", "answer"], 5
    )
    assert msgs[0]["role"] == "system" and "GDPR" in msgs[0]["content"]
    assert "follow_reference" in msgs[0]["content"] and "at most 5 turns" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "Question: Quando?"}


def test_prompt_omits_follow_reference_without_it():
    msgs = build_agent_messages("q", CORPUS, ["search", "read_section", "answer"], 8)
    assert "follow_reference" not in msgs[0]["content"]


def test_nudge_names_answer():
    assert "`answer`" in NUDGE


def test_prompt_keeps_ids_out_of_the_answer_text_and_requires_grounding():
    system = build_agent_messages("q", CORPUS, ["search", "read_section", "answer"], 8)[0]
    assert CITATIONS_ONLY_IN_FIELD in system["content"]
    assert "supported by the tool results" in system["content"]


def test_answer_prompt_keeps_ids_out_of_the_answer_text():
    assert CITATIONS_ONLY_IN_FIELD in build_messages("q", [])[0]["content"]
