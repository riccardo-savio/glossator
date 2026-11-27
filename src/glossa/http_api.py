"""HTTP API: start asks, read run status, stream run steps over SSE."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import anyio
from dbos import DBOS
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from glossa.config import Settings
from glossa.errors import GlossaError, NotFoundError
from glossa.runs import RunDetail, RunSummary, follow_run, get_run, list_runs
from glossa.store.repository import corpus_profiles, get_corpus, list_corpora
from glossa.strategies.base import AskRequest
from glossa.workflows.ask import ask_wf
from glossa.workflows.runtime import ensure_dbos, open_connection, shutdown_dbos


class AskAccepted(BaseModel):
    run_id: str


class ProfileInfo(BaseModel):
    name: str
    chunks: int


class CorpusInfo(BaseModel):
    id: str
    name: str
    language: str
    profiles: list[ProfileInfo]


class HttpAskRequest(AskRequest):
    """``POST /ask`` body: an ``AskRequest`` whose strategy defaults to ``auto``."""

    strategy: Literal["dense", "hybrid", "hybrid+rerank", "agentic", "auto"] = "auto"


def _frame(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


def _events(run_id: str, poll_s: float) -> Iterator[str]:
    for step in follow_run(DBOS, run_id, poll_s):
        yield _frame("step", step.model_dump_json())
    yield _frame("done", get_run(DBOS, run_id).model_dump_json())


def create_app(settings: Settings, poll_s: float = 0.25) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # DBOS cannot be launched inside the running event loop: use a worker thread.
        # A no-op when `glossa serve` (or a test) launched DBOS already.
        owner = await anyio.to_thread.run_sync(ensure_dbos, settings)
        try:
            yield
        finally:
            if owner:
                await anyio.to_thread.run_sync(shutdown_dbos)

    app = FastAPI(title="glossa", lifespan=lifespan)

    @app.exception_handler(NotFoundError)
    def not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(GlossaError)
    def glossa_error(_: Request, exc: GlossaError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=500)

    @app.post("/ask", status_code=202)
    def ask(body: HttpAskRequest) -> AskAccepted:
        request = AskRequest.model_validate(body.model_dump())
        with open_connection() as conn:
            get_corpus(conn, request.corpus_id)
        handle = DBOS.start_workflow(ask_wf, request)
        return AskAccepted(run_id=handle.workflow_id)

    @app.get("/corpora")
    def corpora() -> list[CorpusInfo]:
        with open_connection() as conn:
            return [
                CorpusInfo(
                    id=c.id,
                    name=c.name,
                    language=c.language,
                    profiles=[
                        ProfileInfo(name=n, chunks=k)
                        for n, k in corpus_profiles(conn, c.id).items()
                    ],
                )
                for c in list_corpora(conn)
            ]

    @app.get("/runs")
    def runs(limit: Annotated[int, Query(ge=1, le=500)] = 20) -> list[RunSummary]:
        return list_runs(DBOS, limit)

    @app.get("/runs/{run_id}")
    def run(run_id: str) -> RunDetail:
        return get_run(DBOS, run_id)

    @app.get("/runs/{run_id}/events")
    def run_events(run_id: str) -> StreamingResponse:
        get_run(DBOS, run_id)  # unknown id: plain 404, before the stream opens
        return StreamingResponse(
            _events(run_id, poll_s),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    return app
