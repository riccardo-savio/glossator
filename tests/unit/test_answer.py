import uuid

from glossator.answer import (
    NO_CONTEXT_ANSWER,
    SHORT_ANSWER_NOTE,
    RawAnswer,
    build_messages,
    validate_citations,
)
from glossator.domain import Chunk, ScoredChunk


def sc(name: str, heading: str = "H", text: str = "T") -> ScoredChunk:
    chunk = Chunk(
        id=uuid.uuid5(uuid.NAMESPACE_URL, name),
        section_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        corpus_id="c",
        profile="plain",
        ordinal=0,
        heading=heading,
        text=text,
    )
    return ScoredChunk(chunk=chunk, score=1.0)


def cid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def test_validate_citations_drops_unknown_ids():
    chunks = [sc("a"), sc("b")]
    raw = RawAnswer(answer="x", citations=[cid("a"), "zzz", cid("a")])
    valid, dropped = validate_citations(raw, chunks)
    assert [c.chunk_id for c in valid] == [cid("a")] and dropped == ["zzz"]


def test_validate_citations_keeps_llm_order_and_heading():
    chunks = [sc("a", "Art. 1"), sc("b", "Art. 2")]
    valid, dropped = validate_citations(
        RawAnswer(answer="x", citations=[cid("b"), cid("a")]), chunks
    )
    assert [(c.chunk_id, c.heading) for c in valid] == [(cid("b"), "Art. 2"), (cid("a"), "Art. 1")]
    assert dropped == []


def test_build_messages_formats_blocks():
    messages = build_messages("Q?", [sc("a", "Art. 1", "uno"), sc("b", "Art. 2", "due")])
    assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
    user = messages[1]["content"]
    assert "Q?" in user
    assert f"[{cid('a')}] Art. 1\nuno\n\n[{cid('b')}] Art. 2\ndue" in user


def test_no_context_answers():
    assert set(NO_CONTEXT_ANSWER) == {"it", "en"}


def test_validate_citations_normalizes_case_brackets_and_whitespace():
    chunks = [sc("a"), sc("b")]
    raw = RawAnswer(
        answer="x", citations=[f"[{cid('a').upper()}]", f" {cid('b')} ", cid("a"), "[nope]"]
    )
    valid, dropped = validate_citations(raw, chunks)
    assert [c.chunk_id for c in valid] == [cid("a"), cid("b")]
    assert dropped == ["[nope]"]


def test_short_format_adds_note():
    short = build_messages("q", [], answer_format="short")[1]["content"]
    assert short.endswith(SHORT_ANSWER_NOTE)
    assert SHORT_ANSWER_NOTE not in build_messages("q", [])[1]["content"]


def sc_in(name: str, section: uuid.UUID) -> ScoredChunk:
    s = sc(name)
    return ScoredChunk(chunk=s.chunk.model_copy(update={"section_id": section}), score=1.0)


def test_section_id_citation_resolves_to_seen_chunks_of_that_section():
    section = uuid.uuid4()
    chunks = [sc_in("a", section), sc("x"), sc_in("b", section)]
    valid, dropped = validate_citations(RawAnswer(answer="x", citations=[str(section)]), chunks)
    assert [c.chunk_id for c in valid] == [cid("a"), cid("b")] and dropped == []


def test_section_id_resolves_to_chunks_a_read_of_it_showed():
    article = str(uuid.uuid4())
    chunks = [sc("p1"), sc("p2"), sc("x")]
    valid, dropped = validate_citations(
        RawAnswer(answer="x", citations=[f"[{article.upper()}]"]),
        chunks,
        sections={article: [cid("p1"), cid("p2")]},
    )
    assert [c.chunk_id for c in valid] == [cid("p1"), cid("p2")] and dropped == []


def test_section_id_without_seen_chunks_is_dropped():
    unseen = str(uuid.uuid4())
    valid, dropped = validate_citations(RawAnswer(answer="x", citations=[unseen]), [sc("a")])
    assert valid == [] and dropped == [unseen]


def test_chunk_and_section_citation_do_not_duplicate():
    section = uuid.uuid4()
    chunks = [sc_in("a", section), sc_in("b", section)]
    raw = RawAnswer(answer="x", citations=[cid("b"), str(section)])
    valid, dropped = validate_citations(raw, chunks)
    assert [c.chunk_id for c in valid] == [cid("b"), cid("a")] and dropped == []


def test_long_context_messages_put_the_question_last():
    from glossator.answer import SYSTEM_PROMPT, build_long_context_messages

    chunks = [sc("a", "Art. 1", "uno").chunk, sc("b", "Art. 2", "due").chunk]
    system, user = build_long_context_messages("Quando?", chunks)
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert user["role"] == "user"
    assert user["content"] == (
        f"Context:\n\n[{cid('a')}] Art. 1\nuno\n\n[{cid('b')}] Art. 2\ndue\n\nQuestion: Quando?"
    )
    short = build_long_context_messages("Quando?", chunks, answer_format="short")[1]["content"]
    assert short.endswith(f"Question: Quando?\n\n{SHORT_ANSWER_NOTE}")


def test_estimate_tokens_counts_all_messages():
    from glossator.answer import estimate_tokens

    one = [{"role": "system", "content": "alpha beta gamma"}]
    two = [{"role": "user", "content": "delta epsilon " * 50}]
    assert estimate_tokens(one) > 0
    assert estimate_tokens(one + two) == estimate_tokens(one) + estimate_tokens(two)
    assert estimate_tokens(two) > estimate_tokens(one)
