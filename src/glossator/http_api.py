"""HTTP API: start asks, read run status, stream run steps over SSE."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import anyio
from dbos import DBOS
from fastapi import FastAPI, Query, Request
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel

from glossator.config import Settings
from glossator.errors import GlossatorError, NotFoundError
from glossator.runs import RunDetail, RunSummary, follow_run, get_run, list_runs
from glossator.store.repository import (
    chunks_by_ids,
    corpus_profiles,
    get_corpus,
    list_corpora,
)
from glossator.strategies.base import AskRequest
from glossator.workflows.ask import ask_wf
from glossator.workflows.runtime import ensure_dbos, open_connection, shutdown_dbos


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


class ChunkOut(BaseModel):
    id: str
    corpus_id: str
    profile: str
    heading: str
    text: str
    context: str | None


class HttpAskRequest(AskRequest):
    """``POST /ask`` body: an ``AskRequest`` whose strategy defaults to ``auto``."""

    strategy: Literal["dense", "hybrid", "hybrid+rerank", "agentic", "long-context", "auto"] = (
        "auto"
    )


def _frame(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


def _events(run_id: str, poll_s: float) -> Iterator[str]:
    for step in follow_run(DBOS, run_id, poll_s):
        yield _frame("step", step.model_dump_json())
    yield _frame("done", get_run(DBOS, run_id).model_dump_json())


DEFAULT_WEB_DIR = Path(__file__).resolve().parents[2] / "web" / "dist"
_NOT_BUILT = 'web UI not built: run "npm ci && npm run build" in web/'


def _ui_file(web_dir: Path, path: str) -> Path | None:
    """The file to serve for a /ui/ path: itself if inside the build, else index.html."""
    root = web_dir.resolve()
    try:
        candidate = (root / path).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate
    except (ValueError, OSError):  # e.g. a null byte or an over-long name
        pass
    index = root / "index.html"
    return index if index.is_file() else None


def create_app(settings: Settings, poll_s: float = 0.25) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # DBOS cannot be launched inside the running event loop: use a worker thread.
        # A no-op when `glossator serve` (or a test) launched DBOS already.
        owner = await anyio.to_thread.run_sync(ensure_dbos, settings)
        try:
            yield
        finally:
            if owner:
                await anyio.to_thread.run_sync(shutdown_dbos)

    app = FastAPI(title="glossator", lifespan=lifespan)

    @app.exception_handler(NotFoundError)
    def not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(GlossatorError)
    def glossator_error(_: Request, exc: GlossatorError) -> JSONResponse:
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

    @app.get("/chunks/{chunk_id}")
    def chunk(chunk_id: UUID) -> ChunkOut:
        with open_connection() as conn:
            found = chunks_by_ids(conn, [str(chunk_id)])
        if not found:
            raise NotFoundError(f"chunk not found: {chunk_id}")
        c = found[0]
        return ChunkOut(
            id=str(c.id),
            corpus_id=c.corpus_id,
            profile=c.profile,
            heading=c.heading,
            text=c.text,
            context=c.context,
        )

    @app.get("/runs")
    def runs(
        limit: Annotated[int, Query(ge=1, le=500)] = 20, exclude_eval: bool = False
    ) -> list[RunSummary]:
        return list_runs(DBOS, limit, exclude_eval)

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

    web_dir = settings.web_dir or DEFAULT_WEB_DIR

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    def ui_redirect() -> RedirectResponse:
        return RedirectResponse("/ui/")

    @app.get("/ui/{path:path}", include_in_schema=False)
    def ui(path: str) -> Response:
        file = _ui_file(web_dir, path)
        if file is None:
            return Response(_NOT_BUILT, status_code=503, media_type="text/plain")
        if file.name == "index.html":
            # A missing hashed asset must not turn into the SPA page.
            if path.startswith("assets/"):
                return Response("not found", status_code=404, media_type="text/plain")
            # index.html names the current hashed assets: always revalidate it.
            return FileResponse(file, headers={"Cache-Control": "no-cache"})
        return FileResponse(file)

    return app
