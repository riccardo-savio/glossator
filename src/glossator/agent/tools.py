"""Tools the agent calls to search, read whole sections and follow legal cross-references.

The ``answer`` tool is only declared here; the agent loop handles it.
"""

import json
import time
from uuid import UUID

import psycopg
from pydantic import BaseModel

from glossator.domain import Chunk, Corpus, ScoredChunk, Section
from glossator.errors import NotFoundError
from glossator.inference.base import Embedder, ToolCall, ToolSpec, Usage
from glossator.retrieval import search_chunks
from glossator.store.sections import (
    ancestors,
    child_sections,
    get_section,
    outgoing_references,
    section_chunks,
    section_id_of_chunk,
)

SEARCH_K = 6
SNIPPET_CHARS = 2500
READ_CHAR_LIMIT = 12000

_SECTION_ID = {
    "section_id": {
        "type": "string",
        "description": "A section id (UUID); a chunk id is also accepted.",
    }
}

TOOL_SPECS: dict[str, ToolSpec] = {
    "search": ToolSpec(
        name="search",
        description=(
            "Search the corpus for passages relevant to a query; "
            "use it to find where a topic is regulated."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for."},
                "mode": {
                    "type": "string",
                    "enum": ["hybrid", "dense", "keyword"],
                    "default": "hybrid",
                },
            },
            "required": ["query"],
        },
    ),
    "read_section": ToolSpec(
        name="read_section",
        description=(
            "Read the full text of a section and list its children; "
            "use it when a search snippet is not enough."
        ),
        parameters={"type": "object", "properties": _SECTION_ID, "required": ["section_id"]},
    ),
    "follow_reference": ToolSpec(
        name="follow_reference",
        description="List the sections a section cites; use it to follow legal cross-references.",
        parameters={"type": "object", "properties": _SECTION_ID, "required": ["section_id"]},
    ),
    "answer": ToolSpec(
        name="answer",
        description=(
            "Give the final answer with citations once you have enough evidence; this ends the run."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The answer."},
                "citations": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Chunk ids ([...] prefixes) supporting the answer.",
                },
            },
            "required": ["text", "citations"],
        },
    ),
}


def tool_names(has_references: bool) -> list[str]:
    names = ["search", "read_section", "follow_reference", "answer"]
    return names if has_references else [n for n in names if n != "follow_reference"]


class ToolOutcome(BaseModel):
    call_id: str
    name: str
    arguments: str
    ok: bool
    content: str
    chunks: list[ScoredChunk] = []
    usage: Usage = Usage()
    latency_ms: float = 0.0
    section_id: str | None = None  # read_section: the section whose chunks ``chunks`` shows


class _InputError(Exception):
    """The model's tool input is unusable; the message tells it what to fix."""


def _parse_args(call: ToolCall) -> dict:
    try:
        args = json.loads(call.arguments)
    except json.JSONDecodeError as e:
        raise _InputError(f"arguments are not valid JSON ({e.msg}); send a JSON object") from e
    if not isinstance(args, dict):
        raise _InputError("arguments must be a JSON object")
    return args


def _section_id_arg(args: dict) -> UUID:
    raw = args.get("section_id")
    if not isinstance(raw, str) or not raw:
        raise _InputError("missing required argument 'section_id' (a UUID taken from a result)")
    try:
        return UUID(raw)
    except ValueError as e:
        raise _InputError(f"'section_id' must be a UUID copied from a result, got {raw!r}") from e


def _section(conn: psycopg.Connection, corpus: Corpus, args: dict) -> Section:
    """The section named by ``section_id``; a chunk id resolves to its section.

    Search results show both ids and models often pass the ``[chunk_id]`` instead.
    """
    wanted = _section_id_arg(args)
    try:
        return get_section(conn, corpus.id, wanted)
    except NotFoundError:
        owner = section_id_of_chunk(conn, corpus.id, wanted)
        if owner is None:
            raise
        return get_section(conn, corpus.id, owner)


def _snippet(chunk: Chunk, limit: int | None = None) -> str:
    limit = SNIPPET_CHARS if limit is None else limit
    if len(chunk.text) <= limit:
        return chunk.text
    return chunk.text[:limit] + f"… (truncated: read_section {chunk.section_id} for the full text)"


def format_chunk_block(sc: ScoredChunk, limit: int | None = None) -> str:
    """A chunk as search shows it: id, heading, section id, then the text cut at ``limit``."""
    head = f"[{sc.chunk.id}] {sc.chunk.heading} (section {sc.chunk.section_id})"
    return f"{head}\n{_snippet(sc.chunk, limit)}"


def _search(
    conn: psycopg.Connection, args: dict, corpus: Corpus, profile: str, embedder: Embedder
) -> tuple[str, list[ScoredChunk], Usage]:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise _InputError("missing required argument 'query' (a non-empty string)")
    mode = args.get("mode", "hybrid")
    if mode not in ("hybrid", "dense", "keyword"):
        raise _InputError(f"unknown mode {mode!r}; use one of hybrid, dense, keyword")
    chunks, usage = search_chunks(conn, corpus, profile, query, mode, SEARCH_K, embedder)
    if not chunks:
        return f'No results for "{query}".', [], usage
    blocks = [format_chunk_block(sc) for sc in chunks]
    header = f'Found {len(chunks)} chunks for "{query}" ({mode}):'
    return "\n\n".join([header, *blocks]), chunks, usage


def _read_section(
    conn: psycopg.Connection, args: dict, corpus: Corpus, profile: str
) -> tuple[str, list[ScoredChunk], Usage]:
    section = _section(conn, corpus, args)
    lines = [f"Section {section.id}: {section.label} — {section.heading}"]
    chunks: list[Chunk] = section_chunks(conn, section.id, profile)
    if not chunks:
        for anc in ancestors(conn, section.id):
            chunks = section_chunks(conn, anc.id, profile)
            if chunks:
                lines.append(f"(section {section.id} has no text of its own; showing {anc.label})")
                break
    total = len(lines[0])
    shown: list[ScoredChunk] = []
    for chunk in chunks:
        block = f"[{chunk.id}] {chunk.heading}\n{chunk.text}"
        if shown and total + len(block) > READ_CHAR_LIMIT:
            lines.append("… truncated: read a child section for the rest.")
            break
        lines.append(block)
        total += len(block)
        shown.append(ScoredChunk(chunk=chunk, score=0.0))
    children = child_sections(conn, section.id)
    if children:
        listing = [f"- {c.id} {c.label} — {c.heading}" for c in children]
        lines.append("\n".join(["Children:", *listing]))
    return "\n\n".join(lines), shown, Usage()


def _follow_reference(
    conn: psycopg.Connection, args: dict, corpus: Corpus
) -> tuple[str, list[ScoredChunk], Usage]:
    section = _section(conn, corpus, args)
    refs = outgoing_references(conn, section.id)
    if not refs:
        return f"No resolved references from {section.label}.", [], Usage()
    lines = [f"References from {section.label}:"]
    lines.extend(
        f'- {r.target.id} {r.target.label} — {r.target.heading} (cited as "{r.raw}")' for r in refs
    )
    return "\n".join(lines), [], Usage()


def execute_tool(
    conn: psycopg.Connection,
    call: ToolCall,
    corpus: Corpus,
    profile: str,
    embedder: Embedder,
    allowed: list[str],
) -> ToolOutcome:
    """Run one search/read_section/follow_reference call.

    Input mistakes become an ``ok=False`` outcome whose content starts with ``error: `` so the
    model can correct itself; any other exception propagates.
    """
    start = time.perf_counter()
    chunks: list[ScoredChunk] = []
    usage = Usage()
    read_id: str | None = None
    try:
        if call.name not in allowed or call.name not in (
            "search",
            "read_section",
            "follow_reference",
        ):
            raise _InputError(f"unknown tool {call.name!r}; available tools: {', '.join(allowed)}")
        args = _parse_args(call)
        if call.name == "search":
            content, chunks, usage = _search(conn, args, corpus, profile, embedder)
        elif call.name == "read_section":
            content, chunks, usage = _read_section(conn, args, corpus, profile)
            read_id = str(args["section_id"]).strip().lower()
        else:
            content, chunks, usage = _follow_reference(conn, args, corpus)
        ok = True
    except _InputError as e:
        ok, content = False, f"error: {e}"
    except NotFoundError as e:
        ok, content = False, f"error: {e}; use a section id returned by search or read_section"
    return ToolOutcome(
        call_id=call.id,
        name=call.name,
        arguments=call.arguments,
        ok=ok,
        content=content,
        chunks=chunks if ok else [],
        usage=usage,
        latency_ms=(time.perf_counter() - start) * 1000,
        section_id=read_id if ok else None,
    )
