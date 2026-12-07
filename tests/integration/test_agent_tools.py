import json
from uuid import uuid4

import pytest
from tests.fakes import HashEmbedder

import glossator.agent.tools as tools
from glossator.agent.tools import READ_CHAR_LIMIT, TOOL_SPECS, execute_tool, tool_names
from glossator.domain import Corpus, chunk_id, document_id, section_id
from glossator.inference.base import ToolCall

GDPR = Corpus(id="gdpr", name="GDPR", language="it")


def run_tool(conn, name, args, allowed=None):
    raw = args if isinstance(args, str) else json.dumps(args)
    call = ToolCall(id="c1", name=name, arguments=raw)
    return execute_tool(
        conn, call, GDPR, "plain", HashEmbedder(8), allowed or tool_names(has_references=True)
    )


@pytest.fixture
def sid(indexed_gdpr):
    return lambda key: section_id(indexed_gdpr, key)


def test_tool_names_and_specs():
    assert tool_names(True) == ["search", "read_section", "follow_reference", "answer"]
    assert "follow_reference" not in tool_names(False)
    assert set(TOOL_SPECS) == set(tool_names(True))
    assert TOOL_SPECS["answer"].parameters["required"] == ["text", "citations"]


def test_search_lists_chunks_with_ids(conn, indexed_gdpr):
    out = run_tool(conn, "search", {"query": "consenso", "mode": "keyword"})
    assert out.ok and out.content.startswith("Found ") and "(section " in out.content
    assert out.chunks and out.latency_ms >= 0


def test_search_no_results(conn, indexed_gdpr):
    out = run_tool(conn, "search", {"query": "zzzqqq", "mode": "keyword"})
    assert out.ok and out.content == 'No results for "zzzqqq".'


@pytest.mark.parametrize("query", ["", "   "])
def test_blank_search_is_an_error(conn, indexed_gdpr, query):
    out = run_tool(conn, "search", {"query": query})
    assert not out.ok and out.content.startswith("error: ")


def test_read_section_of_point_falls_back_to_paragraph(conn, indexed_gdpr, sid):
    out = run_tool(conn, "read_section", {"section_id": str(sid("art-6/par-1/pt-a"))})
    assert out.ok and "has no text of its own" in out.content and out.chunks
    assert all(c.score == 0.0 for c in out.chunks)


def test_read_section_lists_children(conn, indexed_gdpr, sid):
    out = run_tool(conn, "read_section", {"section_id": str(sid("chapter-II"))})
    assert "Children:" in out.content and len(out.content) < READ_CHAR_LIMIT + 2000


def test_read_section_truncates(conn, indexed_gdpr, sid, monkeypatch):
    monkeypatch.setattr(tools, "READ_CHAR_LIMIT", 300)
    out = run_tool(conn, "read_section", {"section_id": str(sid("chapter-II"))})
    assert "… truncated: read a child section for the rest." in out.content
    assert "Children:" in out.content


def test_follow_reference(conn, indexed_gdpr, sid):
    out = run_tool(conn, "follow_reference", {"section_id": str(sid("art-6"))})
    assert out.ok and out.content.startswith("References from ")


@pytest.mark.parametrize(
    "name,args",
    [
        ("read_section", "{not json"),
        ("read_section", {"section_id": "art-6"}),
        ("read_section", {}),
        ("read_section", {"section_id": str(uuid4())}),
        ("search", {"query": "x", "mode": "fuzzy"}),
        ("search", {}),
        ("delete_all", {}),
    ],
)
def test_bad_tool_input_is_an_error_message(conn, indexed_gdpr, name, args):
    out = run_tool(conn, name, args)
    assert not out.ok and out.content.startswith("error: ")


def test_other_corpus_section_is_an_error(conn, two_corpora_indexed):
    other = section_id(document_id("other", "file:other"), "art-6")
    out = run_tool(conn, "read_section", {"section_id": str(other)})
    assert not out.ok and out.content.startswith("error: ")


def test_follow_reference_not_allowed_when_hidden(conn, indexed_gdpr, sid):
    out = run_tool(
        conn,
        "follow_reference",
        {"section_id": str(sid("art-6"))},
        allowed=tool_names(has_references=False),
    )
    assert not out.ok


def test_read_section_accepts_a_chunk_id(conn, indexed_gdpr, sid):
    # models confuse the [chunk_id] and the section id shown in search results
    paragraph = sid("art-6/par-1")
    out = run_tool(conn, "read_section", {"section_id": str(chunk_id(paragraph, "plain", 0))})
    assert out.ok and out.content.startswith(f"Section {paragraph}:")


def test_follow_reference_accepts_a_chunk_id(conn, indexed_gdpr, sid):
    out = run_tool(
        conn, "follow_reference", {"section_id": str(chunk_id(sid("art-6/par-1"), "plain", 0))}
    )
    assert out.ok


def test_chunk_id_of_another_corpus_is_rejected(conn, two_corpora_indexed):
    other = section_id(document_id("other", "file:other"), "art-6/par-1")
    out = run_tool(conn, "read_section", {"section_id": str(chunk_id(other, "plain", 0))})
    assert not out.ok and out.content.startswith("error: ")


def test_truncated_snippet_says_how_to_read_the_rest(conn, indexed_gdpr, monkeypatch):
    monkeypatch.setattr(tools, "SNIPPET_CHARS", 40)
    out = run_tool(conn, "search", {"query": "consenso", "mode": "keyword"})
    first = out.chunks[0].chunk
    assert f"(truncated: read_section {first.section_id} for the full text)" in out.content
