import uuid

from tests.fakes import ScriptedChat

from glossator.chunking import count_tokens
from glossator.contextual import (
    CONTEXT_MAX_CHARS,
    CONTEXT_WINDOW_TOKENS,
    context_windows,
    contextualize_chunk,
)
from glossator.domain import Chunk


def chunk(key: str, text: str) -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        section_id=uuid.uuid5(uuid.NAMESPACE_URL, key),
        document_id=uuid.uuid4(),
        corpus_id="c",
        profile="contextual",
        ordinal=0,
        heading="H",
        text=text,
    )


def test_context_window_groups_by_top_level_section_and_truncates():
    a1, a2, b = chunk("art-6/par-1", "uno"), chunk("art-6/par-2", "due"), chunk("art-7", "tre")
    top = {a1.section_id: "art-6", a2.section_id: "art-6", b.section_id: "art-7"}
    windows = context_windows([a1, a2, b], top, "GDPR")
    assert "uno" in windows[a2.id] and "due" in windows[a1.id] and "tre" not in windows[a1.id]
    assert windows[a1.id].startswith("GDPR\n\n")
    long = chunk("art-9", "parola " * 5000)
    window = context_windows([long], {long.section_id: "art-9"}, "T")[long.id]
    assert count_tokens(window) <= CONTEXT_WINDOW_TOKENS


def test_contextualize_chunk_truncates_and_strips():
    chat = ScriptedChat([{"context": "  " + "x" * 2000 + " "}])
    text, usage = contextualize_chunk(chat, "window", chunk("art-1", "t"), "it")
    assert len(text) == CONTEXT_MAX_CHARS and usage.calls == 1
    assert "Italian" in chat.received[0][0]["content"]
    assert "<document>" in chat.received[0][1]["content"]
