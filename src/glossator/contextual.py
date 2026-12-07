"""Contextual retrieval: an LLM-written sentence or two that situates each chunk in its document.

The context is stored next to the chunk and indexed with it (BM25 field and embedding input,
see ``Chunk.index_text``), so a chunk such as "the controller shall notify within 72 hours"
is retrievable by the article and subject it belongs to.
"""

from uuid import UUID

from pydantic import BaseModel

from glossator.chunking import _encoder
from glossator.domain import Chunk, Language
from glossator.inference.base import ChatModel, Usage

CONTEXTUAL = "contextual"
CONTEXT_WINDOW_TOKENS = 2000
CONTEXT_MAX_CHARS = 1000

_LANGUAGE_NAMES = {"it": "Italian", "en": "English"}


class ChunkContext(BaseModel):
    context: str


def context_windows(
    chunks: list[Chunk], top_keys: dict[UUID, str], doc_title: str
) -> dict[UUID, str]:
    """Per chunk, the text of its top-level section (title first), cut to the token budget.

    ``top_keys[section_id]`` is the section key up to the first ``/``: chunks sharing it
    share a window.
    """
    texts: dict[str, list[str]] = {}
    for c in chunks:
        texts.setdefault(top_keys[c.section_id], []).append(c.text)
    encoder = _encoder()
    windows: dict[str, str] = {}
    for key, parts in texts.items():
        window = doc_title + "\n\n" + "\n\n".join(parts)
        tokens = encoder.encode(window)
        if len(tokens) > CONTEXT_WINDOW_TOKENS:
            window = encoder.decode(tokens[:CONTEXT_WINDOW_TOKENS])
        windows[key] = window
    return {c.id: windows[top_keys[c.section_id]] for c in chunks}


def build_context_messages(window: str, chunk: Chunk, language: Language) -> list[dict]:
    system = (
        "You situate a chunk of a document within the whole document, to improve search "
        "retrieval of the chunk. Write 1-2 short sentences, in "
        f"{_LANGUAGE_NAMES[language]}, stating what the chunk is about and where it sits "
        "(article, subject, who it concerns). Do not repeat the chunk. "
        'Answer in JSON: {"context": string}.'
    )
    user = f"<document>\n{window}\n</document>\n<chunk>\n{chunk.heading}\n{chunk.text}\n</chunk>"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def contextualize_chunk(
    chat: ChatModel, window: str, chunk: Chunk, language: Language
) -> tuple[str, Usage]:
    result, usage = chat.complete_json(
        build_context_messages(window, chunk, language), ChunkContext
    )
    return result.context.strip()[:CONTEXT_MAX_CHARS], usage
