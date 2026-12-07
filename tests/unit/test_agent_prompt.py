from glossator.agent.prompt import NUDGE, build_agent_messages
from glossator.answer import CITATIONS_ONLY_IN_FIELD, SHORT_ANSWER_NOTE, build_messages
from glossator.domain import Corpus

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


def test_agent_prompt_is_domain_neutral_and_short_aware():
    corpus = Corpus(id="h", name="HotpotQA", language="en")
    tools = ["search", "read_section", "answer"]
    system = build_agent_messages("q", corpus, tools, 8, "short")[0]["content"]
    assert 'about the document collection "HotpotQA"' in system
    assert "legal" not in system and "article" not in system and SHORT_ANSWER_NOTE in system
    assert SHORT_ANSWER_NOTE not in build_agent_messages("q", corpus, tools, 8)[0]["content"]


def _seed():
    import uuid

    from glossator.domain import Chunk, ScoredChunk

    chunk = Chunk(
        id=uuid.uuid5(uuid.NAMESPACE_URL, "seed"),
        section_id=uuid.uuid5(uuid.NAMESPACE_URL, "sec"),
        document_id=uuid.uuid4(),
        corpus_id="gdpr",
        profile="plain",
        ordinal=0,
        heading="GDPR — Articolo 61, paragrafo 8",
        text="testo del paragrafo",
    )
    return [ScoredChunk(chunk=chunk, score=0.5)]


def test_seed_blocks_in_user_message():
    from glossator.agent.tools import format_chunk_block

    seed = _seed()
    msgs = build_agent_messages("Quando?", CORPUS, ["search", "answer"], 8, seed=seed)
    user = msgs[1]["content"]
    assert user.startswith("Question: Quando?\n")
    assert "Results of a first search for the question" in user
    assert format_chunk_block(seed[0], 500) in user
    assert f"[{seed[0].chunk.id}]" in user and f"(section {seed[0].chunk.section_id})" in user


def test_unseeded_prompt_unchanged():
    assert build_agent_messages("q", CORPUS, ["search", "answer"], 8, seed=[]) == (
        build_agent_messages("q", CORPUS, ["search", "answer"], 8)
    )


def test_seed_blocks_are_short_excerpts():
    from glossator.agent.prompt import SEED_EXCERPT_CHARS

    [seed] = _seed()
    long = seed.model_copy(update={"chunk": seed.chunk.model_copy(update={"text": "x" * 5000})})
    user = build_agent_messages("q", CORPUS, ["search", "answer"], 8, seed=[long])[1]["content"]
    assert "x" * SEED_EXCERPT_CHARS in user and "x" * (SEED_EXCERPT_CHARS + 1) not in user
    assert f"read_section {long.chunk.section_id}" in user
