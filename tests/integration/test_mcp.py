"""MCP server: in-memory client for the tools, a real stdio subprocess for the protocol."""

import asyncio
import os
import tempfile

import pytest
from dbos import DBOS
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from tests.fakes import fake_env
from tests.integration.test_cli import GDPR_FILE_SOURCE, REPO_ROOT, run

from glossator.mcp_server import build_mcp
from glossator.runs import list_runs

pytestmark = pytest.mark.integration


def listed_tools(settings) -> set[str]:
    async def go():
        async with Client(build_mcp(settings)) as client:
            return {t.name for t in await client.list_tools()}

    return asyncio.run(go())


def call(settings, name, args):
    async def go():
        async with Client(build_mcp(settings)) as client:
            return (await client.call_tool(name, args)).data

    return asyncio.run(go())


def call_error(settings, name, args) -> str:
    async def go():
        async with Client(build_mcp(settings)) as client:
            return await client.call_tool(name, args, raise_on_error=False)

    result = asyncio.run(go())
    assert result.is_error
    return result.content[0].text


def test_mcp_lists_tools(dbos_runtime):
    assert listed_tools(dbos_runtime) == {"ask", "search", "list_corpora"}


def test_mcp_list_corpora(dbos_runtime, indexed_gdpr):
    corpora = call(dbos_runtime, "list_corpora", {})
    assert [(c["id"], c["language"]) for c in corpora] == [("gdpr", "it")]


def test_mcp_search_returns_chunks(dbos_runtime, indexed_gdpr):
    hits = call(dbos_runtime, "search", {"corpus_id": "gdpr", "query": "consenso", "k": 3})
    assert len(hits) == 3
    assert {"chunk_id", "section_id", "heading", "text", "score"} <= hits[0].keys()


def test_mcp_search_keyword_mode(dbos_runtime, indexed_gdpr):
    hits = call(
        dbos_runtime, "search", {"corpus_id": "gdpr", "query": "consenso", "mode": "keyword"}
    )
    assert hits


@pytest.mark.parametrize(
    "args",
    [
        {"query": "   "},
        {"query": "x", "k": 0},
        {"query": "x", "k": 51},
        {"query": "x", "mode": "bogus"},
    ],
)
def test_mcp_search_rejects_bad_input(dbos_runtime, indexed_gdpr, args):
    call_error(dbos_runtime, "search", {"corpus_id": "gdpr", **args})


def test_mcp_ask_agentic(dbos_runtime, indexed_gdpr):  # CitingChat: search then answer
    res = call(
        dbos_runtime,
        "ask",
        {"corpus_id": "gdpr", "question": "consenso", "strategy": "agentic"},
    )
    assert res["citations"] and res["steps"] == 2


def test_mcp_ask_accepts_a_profile(dbos_runtime, indexed_gdpr):
    # indexed_gdpr has only the plain profile: contextual is accepted and simply finds nothing
    res = call(dbos_runtime, "ask", {"corpus_id": "gdpr", "question": "consenso"})
    assert res["citations"]
    ctx = call(
        dbos_runtime, "ask", {"corpus_id": "gdpr", "question": "consenso", "profile": "contextual"}
    )
    assert not ctx["citations"]
    call_error(
        dbos_runtime, "ask", {"corpus_id": "gdpr", "question": "consenso", "profile": "nope"}
    )


def test_mcp_ask_rejects_bad_max_steps(dbos_runtime, indexed_gdpr):
    call_error(
        dbos_runtime,
        "ask",
        {"corpus_id": "gdpr", "question": "x", "strategy": "agentic", "max_steps": 99},
    )


def test_mcp_unknown_corpus_is_tool_error(dbos_runtime):
    before = len(list_runs(DBOS, 100))
    assert "nope" in call_error(dbos_runtime, "ask", {"corpus_id": "nope", "question": "x"})
    assert "nope" in call_error(dbos_runtime, "search", {"corpus_id": "nope", "query": "x"})
    assert len(list_runs(DBOS, 100)) == before  # no run was created


def test_mcp_stdio_smoke(make_database):
    """A real `glossator mcp` subprocess: any stray stdout byte would break the handshake."""
    env = {**os.environ, **fake_env(make_database()), "PYTHONPATH": str(REPO_ROOT)}
    run(["db", "init"], env)
    run(["corpus", "create", "gdpr", "--name", "GDPR", "--lang", "it"], env)
    run(["ingest", "gdpr", GDPR_FILE_SOURCE], env)

    async def go():
        transport = StdioTransport(
            command="uv",
            args=["run", "--project", str(REPO_ROOT), "--no-sync", "glossator", "mcp"],
            env=env,
            cwd=tempfile.mkdtemp(),  # not the repo: no stray `.env`
        )
        async with Client(transport) as client:
            corpora = (await client.call_tool("list_corpora", {})).data
            hits = (
                await client.call_tool("search", {"corpus_id": "gdpr", "query": "consenso"})
            ).data
            answer = (
                await client.call_tool(
                    "ask", {"corpus_id": "gdpr", "question": "consenso", "strategy": "agentic"}
                )
            ).data
            return corpora, hits, answer

    corpora, hits, answer = asyncio.run(asyncio.wait_for(go(), 120))
    assert corpora == [{"id": "gdpr", "name": "GDPR", "language": "it"}]
    assert hits
    assert answer["citations"]  # a DBOS workflow ran without polluting stdout


def test_mcp_ask_defaults_to_auto(dbos_runtime, indexed_gdpr):
    res = call(dbos_runtime, "ask", {"corpus_id": "gdpr", "question": "consenso"})
    assert res["route"]["route"] == "answer" and res["citations"]


def test_mcp_ask_long_context_does_not_list_every_chunk(dbos_runtime, conn, indexed_gdpr):
    n = conn.execute(
        "SELECT count(*) FROM chunks WHERE corpus_id = 'gdpr' AND profile = 'plain'"
    ).fetchone()[0]
    res = call(
        dbos_runtime,
        "ask",
        {"corpus_id": "gdpr", "question": "consenso", "strategy": "long-context"},
    )
    assert res["retrieved"] == [] and res["context_chunks"] == n
    assert res["answer"] and res["citations"]
