"""Run inspection: DBOS workflow status and step checkpoints turned into a readable trace.

A run is one ``ask_wf`` workflow. The readers work against anything with DBOS's
``list_workflows`` / ``list_workflow_steps`` methods: the ``DBOS`` class (in a process that runs
workflows) or a ``DBOSClient`` (in a process that only reads, see ``open_client``).
"""

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Protocol

from dbos import DBOSClient
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from glossator.answer import AskResult
from glossator.config import Settings
from glossator.errors import NotFoundError
from glossator.inference.base import Usage
from glossator.strategies.base import AskRequest
from glossator.workflows.runtime import EVAL_QUEUE

ASK_WORKFLOW = "ask_wf"
TERMINAL = {"SUCCESS", "ERROR", "CANCELLED", "MAX_RECOVERY_ATTEMPTS_EXCEEDED"}
_ARG_CHARS = 60


class RunReader(Protocol):
    def list_workflows(self, **kw: Any) -> list[Any]: ...

    def list_workflow_steps(self, workflow_id: str, **kw: Any) -> list[Any]: ...


@contextmanager
def open_client(settings: Settings) -> Iterator[DBOSClient]:
    """A read-only handle on the DBOS system database; it does not start or recover workflows."""
    client = DBOSClient(system_database_url=settings.database_url)
    try:
        yield client
    finally:
        client.destroy()


class RunStep(BaseModel):
    index: int
    name: str
    ok: bool
    summary: str
    usage: Usage | None = None
    latency_ms: float | None = None
    detail: dict = {}


class RunSummary(BaseModel):
    run_id: str
    status: str
    created_at: datetime
    corpus_id: str
    strategy: str
    question: str
    usage: Usage | None


class RunDetail(BaseModel):
    run_id: str
    status: str
    created_at: datetime
    request: AskRequest
    result: AskResult | None
    error: str | None
    steps: list[RunStep]


def _first_line(text: str) -> str:
    return text.splitlines()[0] if text else ""


def _format_call(name: str, arguments: str) -> str:
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        args = None
    if not isinstance(args, dict):
        return f"{name}({arguments[:_ARG_CHARS]})"
    parts = []
    for key, value in args.items():
        text = json.dumps(value, ensure_ascii=False)
        if len(text) > _ARG_CHARS:
            text = text[: _ARG_CHARS - 1] + "…"
        parts.append(f"{key}={text}")
    return f"{name}({', '.join(parts)})"


def _chunk_rows(chunks: list) -> list[dict]:
    return [
        {"chunk_id": str(sc.chunk.id), "heading": sc.chunk.heading, "score": sc.score}
        for sc in chunks
    ]


def _answer_detail(raw) -> dict:
    return {"answer": raw.answer, "citations": list(raw.citations)}


def _describe(name: str, output: Any) -> tuple[str, bool, Usage | None, float | None, dict]:
    """(summary, ok, usage, measured latency, detail) of a completed step's output."""
    match name:
        case "corpus_step":
            return (
                f"corpus {output.id} ({output.language})",
                True,
                None,
                None,
                {"corpus": output.model_dump(mode="json")},
            )
        case "capabilities_step":
            return f"tools: {', '.join(output)}", True, None, None, {"tools": list(output)}
        case "retrieve_step":
            chunks, usage, ms = output
            return (
                f"retrieved {len(chunks)} chunks",
                True,
                usage,
                ms,
                {"chunks": _chunk_rows(chunks)},
            )
        case "rerank_step":
            chunks, ms = output
            return (
                f"reranked to {len(chunks)} chunks",
                True,
                None,
                ms,
                {"chunks": _chunk_rows(chunks)},
            )
        case "context_step":
            refs, estimate, ms = output
            return (
                f"context: {len(refs)} chunks, ~{estimate} tokens",
                True,
                None,
                ms,
                {"chunks": len(refs), "estimated_tokens": estimate},
            )
        case "generate_step" | "finalize_step" | "long_answer_step":
            raw, usage, ms = output
            return (
                f"answer with {len(raw.citations)} citations",
                True,
                usage,
                ms,
                _answer_detail(raw),
            )
        case "agent_turn_step":
            turn = output.turn
            if turn.tool_calls:
                calls = "; ".join(_format_call(c.name, c.arguments) for c in turn.tool_calls)
            else:
                calls = "(no tool call)"
            detail = {
                "content": turn.content,
                "tool_calls": [c.model_dump(mode="json") for c in turn.tool_calls],
            }
            return f"model → {calls}", True, output.usage, output.latency_ms, detail
        case "tool_step":
            detail = {
                "call_id": output.call_id,
                "name": output.name,
                "arguments": output.arguments,
                "content": output.content,
                "chunks": _chunk_rows(output.chunks),
            }
            summary = f"{output.name}: {_first_line(output.content)}"
            return summary, output.ok, output.usage, output.latency_ms, detail
        case "route_signals_step":
            return (
                f"signals: {len(output.headings)} headings, "
                f"{len(output.uncovered)} uncovered references",
                True,
                None,
                None,
                output.model_dump(mode="json"),
            )
        case "route_step":
            return (
                f"route → {output.route}: {output.reason}",
                True,
                output.usage,
                output.latency_ms,
                output.model_dump(mode="json"),
            )
        case _:
            return name, True, None, None, {"output": to_jsonable_python(output, fallback=repr)}


def _to_step(info: dict) -> RunStep:
    name = info["function_name"]
    started, completed = info.get("started_at_epoch_ms"), info.get("completed_at_epoch_ms")
    elapsed = float(completed - started) if started is not None and completed is not None else None
    error = info.get("error")
    if error is not None:
        message = f"{type(error).__name__}: {error}"
        return RunStep(
            index=info["function_id"],
            name=name,
            ok=False,
            summary=f"{name}: error: {message}",
            latency_ms=elapsed,
            detail={"error": message},
        )
    try:
        summary, ok, usage, measured, detail = _describe(name, info.get("output"))
    except (AttributeError, TypeError, ValueError):  # output shape we do not know: stay generic
        summary, ok, usage, measured = name, True, None, None
        detail = {"output": to_jsonable_python(info.get("output"), fallback=repr)}
    return RunStep(
        index=info["function_id"],
        name=name,
        ok=ok,
        summary=summary,
        usage=usage,
        latency_ms=measured if measured is not None else elapsed,
        detail=detail,
    )


def _request_of(status: Any) -> AskRequest:
    inp = status.input or {}
    args, kwargs = inp.get("args") or (), inp.get("kwargs") or {}
    req = args[0] if args else kwargs.get("req")
    return req if isinstance(req, AskRequest) else AskRequest.model_validate(req)


def _created_at(status: Any) -> datetime:
    return datetime.fromtimestamp(status.created_at / 1000, tz=UTC)


def _result_of(status: Any) -> AskResult | None:
    return status.output if isinstance(status.output, AskResult) else None


def _fetch(reader: RunReader, run_id: str) -> Any:
    found = reader.list_workflows(
        workflow_ids=[run_id], name=ASK_WORKFLOW, load_input=True, load_output=True
    )
    if not found or found[0].name != ASK_WORKFLOW:
        raise NotFoundError(f"run {run_id!r} not found")
    return found[0]


def _steps(reader: RunReader, run_id: str) -> list[dict]:
    return reader.list_workflow_steps(run_id, load_output=True)


_PAGE = 200


def _newest_non_eval_ids(reader: RunReader, limit: int) -> list[str]:
    """Ids of the newest ``limit`` ask runs not enqueued on the eval queue, newest first."""
    ids: list[str] = []
    offset = 0
    while True:
        page = reader.list_workflows(
            name=ASK_WORKFLOW,
            sort_desc=True,
            limit=_PAGE,
            offset=offset,
            load_input=False,
            load_output=False,
        )
        ids += [st.workflow_id for st in page if st.queue_name != EVAL_QUEUE]
        if len(ids) >= limit or len(page) < _PAGE:
            return ids[:limit]
        offset += _PAGE


def list_runs(reader: RunReader, limit: int = 20, exclude_eval: bool = False) -> list[RunSummary]:
    """The most recent ``ask`` runs, newest first; ``exclude_eval`` skips the eval queue's."""
    if exclude_eval:
        ids = _newest_non_eval_ids(reader, limit)
        if not ids:
            return []
        statuses = reader.list_workflows(
            workflow_ids=ids, name=ASK_WORKFLOW, sort_desc=True, load_input=True, load_output=True
        )
    else:
        statuses = reader.list_workflows(
            name=ASK_WORKFLOW, limit=limit, sort_desc=True, load_input=True, load_output=True
        )
    summaries = []
    for st in statuses:
        req, result = _request_of(st), _result_of(st)
        summaries.append(
            RunSummary(
                run_id=st.workflow_id,
                status=st.status,
                created_at=_created_at(st),
                corpus_id=req.corpus_id,
                strategy=req.strategy,
                question=req.question,
                usage=result.usage if result else None,
            )
        )
    return summaries


def get_run(reader: RunReader, run_id: str) -> RunDetail:
    """Request, result and step-by-step trace of a run; ``NotFoundError`` if it is not an ask."""
    st = _fetch(reader, run_id)
    return RunDetail(
        run_id=st.workflow_id,
        status=st.status,
        created_at=_created_at(st),
        request=_request_of(st),
        result=_result_of(st),
        error=str(st.error) if st.error is not None else None,
        steps=[_to_step(i) for i in _steps(reader, run_id)],
    )


def follow_run(reader: RunReader, run_id: str, poll_s: float = 0.25) -> Iterator[RunStep]:
    """Yield each step of a run once, as soon as it completes, until the run is terminal."""
    emitted: set[int] = set()
    while True:
        status = _fetch(reader, run_id).status
        terminal = status in TERMINAL
        # Steps are read after the status: once terminal, this read is the last one needed.
        for info in sorted(_steps(reader, run_id), key=lambda i: i["function_id"]):
            if info["function_id"] in emitted:
                continue
            if info.get("completed_at_epoch_ms") is None and not terminal:
                continue
            emitted.add(info["function_id"])
            yield _to_step(info)
        if terminal:
            return
        time.sleep(poll_s)


__all__ = [
    "TERMINAL",
    "RunDetail",
    "RunReader",
    "RunStep",
    "RunSummary",
    "follow_run",
    "get_run",
    "list_runs",
    "open_client",
]
