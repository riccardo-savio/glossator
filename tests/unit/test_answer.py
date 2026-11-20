import uuid

from glossa.answer import (
    NO_CONTEXT_ANSWER,
    SHORT_ANSWER_NOTE,
    RawAnswer,
    build_messages,
    validate_citations,
)
from glossa.domain import Chunk, ScoredChunk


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
