"""The process-wide DBOS runtime, on glossator's own Postgres database.

DBOS keeps its system tables (workflow status, step checkpoints, queues) in the ``dbos``
schema of ``DATABASE_URL``: one database holds both glossator's data and workflow state.

DBOS is a singleton: ``init_dbos`` launches it once per process and is a no-op afterwards.
Queues are rows in the DBOS system database (dbos 3.6), so they can only be registered
once DBOS is launched; ``ingest_queue()`` and ``eval_queue()`` look a queue up when a
workflow needs it.
"""

import hashlib
import importlib
import importlib.metadata
import inspect
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from dbos import DBOS, Queue

from glossator.config import Settings
from glossator.db.connection import connect
from glossator.db.migrate import check_embed_dim, migrate
from glossator.errors import ConfigError, GlossatorError
from glossator.telemetry import setup_tracing, tracing_enabled

APP_NAME = "glossator"
INGEST_QUEUE = "ingest"
EVAL_QUEUE = "eval"

# Modules whose code a workflow replay depends on. DBOS hashes only the ``@DBOS.workflow``
# functions, so loop helpers must be covered here or a changed loop would be "recovered".
VERSIONED_MODULES = (
    "glossator.agent.prompt",
    "glossator.agent.tools",
    "glossator.answer",
    "glossator.contextual",
    "glossator.domain",
    "glossator.eval.workflow",
    "glossator.inference.base",
    "glossator.routing",
    "glossator.strategies.base",
    "glossator.workflows.agentic",
    "glossator.workflows.ask",
    "glossator.workflows.ingest",
)

_settings: Settings | None = None


def hash_sources(sources: dict[str, str]) -> str:
    """Stable version string for ``{module name: source text}``."""
    digest = hashlib.sha256()
    for name in sorted(sources):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(sources[name].encode())
        digest.update(b"\0")
    return digest.hexdigest()[:32]


def version_inputs() -> dict[str, str]:
    """What the application version covers: replay-relevant sources, DBOS release, app name.

    DBOS's own version hash includes its release and the app name; a custom version must
    too, or a DBOS upgrade would recover runs checkpointed by the previous release.
    """
    inputs = {name: inspect.getsource(importlib.import_module(name)) for name in VERSIONED_MODULES}
    inputs["dbos"] = importlib.metadata.version("dbos")
    inputs["app"] = APP_NAME
    return inputs


def application_version() -> str:
    """DBOS application version: pending runs are only recovered by identical workflow code."""
    return hash_sources(version_inputs())


class _HideExpectedErrors(logging.Filter):
    """Drop DBOS's traceback log for ``GlossatorError``: the CLI reports it in one line."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not isinstance(exc, GlossatorError)


def init_dbos(settings: Settings) -> None:
    """Migrate the schema, check ``EMBED_DIM``, launch DBOS and register the queues.

    Launching also recovers this executor's workflows left pending by a crashed process.
    """
    global _settings
    if _settings is not None:
        if settings.database_url != _settings.database_url:
            raise ConfigError("DBOS is already running on another database in this process")
        return
    with connect(settings) as conn:
        migrate(conn, settings.embed_dim)
        check_embed_dim(conn, settings.embed_dim)
    # Workflows must be registered before launch.
    import glossator.eval.workflow  # noqa: F401
    import glossator.workflows.ask  # noqa: F401
    import glossator.workflows.ingest  # noqa: F401

    # Set before launch: recovered workflows may start running steps right away.
    _settings = settings
    try:
        # Before DBOS(): it reuses the global tracer provider, so its workflow and step
        # spans become the parents of glossator's GenAI spans.
        setup_tracing(settings.otel_service_name, settings.otel_exporter_otlp_endpoint)
        config: dict = {
            "name": APP_NAME,
            "application_version": application_version(),
            "system_database_url": settings.database_url,
            "log_level": "WARNING",
        }
        if tracing_enabled():
            config |= {"enable_otlp": True, "otel_attribute_format": "semconv"}
        DBOS(config=config)
        DBOS.launch()
        logging.getLogger("dbos").addFilter(_HideExpectedErrors())
        DBOS.register_queue(
            INGEST_QUEUE,
            global_concurrency=settings.ingest_concurrency,
            on_conflict="always_update",
        )
        # The rate limit counts ask runs started per minute, across processes. A queue
        # worker started by launch polls once with the config stored before this update,
        # so a changed EVAL_CONCURRENCY / EVAL_RATE_LIMIT applies from its second poll.
        limiter = (
            {"limit": settings.eval_rate_limit, "period": 60}
            if settings.eval_rate_limit is not None
            else None
        )
        DBOS.register_queue(
            EVAL_QUEUE,
            global_concurrency=settings.eval_concurrency,
            limiter=limiter,
            on_conflict="always_update",
        )
    except BaseException:
        _settings = None
        DBOS.destroy()
        raise


def shutdown_dbos() -> None:
    """Stop DBOS; workflows still running are recovered by the next launch."""
    global _settings
    DBOS.destroy()
    _settings = None


def ensure_dbos(settings: Settings) -> bool:
    """Launch DBOS unless it already runs; return True if this call launched it.

    Must run outside an event loop (``DBOS.register_queue`` refuses to run inside one):
    async callers run it in a worker thread.
    """
    owner = _settings is None
    init_dbos(settings)
    return owner


@contextmanager
def dbos_session(settings: Settings) -> Iterator[None]:
    """Run a block with DBOS launched; shut it down afterwards only if this block launched it."""
    owner = ensure_dbos(settings)
    try:
        yield
    finally:
        if owner:
            shutdown_dbos()


def current_settings() -> Settings:
    """Settings the runtime was launched with (used by workflow steps)."""
    if _settings is None:
        raise ConfigError("DBOS runtime not initialized: call init_dbos first")
    return _settings


def open_connection() -> psycopg.Connection:
    """Autocommit connection on the runtime's database (for use inside workflow steps)."""
    conn = connect(current_settings())
    conn.autocommit = True
    return conn


def ingest_queue() -> Queue:
    queue = DBOS.retrieve_queue(INGEST_QUEUE)
    if queue is None:
        raise ConfigError(f"queue {INGEST_QUEUE!r} not registered: call init_dbos first")
    return queue


def eval_queue() -> Queue:
    queue = DBOS.retrieve_queue(EVAL_QUEUE)
    if queue is None:
        raise ConfigError(f"queue {EVAL_QUEUE!r} not registered: call init_dbos first")
    return queue


def wait_for_pending_workflows() -> tuple[int, int]:
    """Wait until every pending or enqueued workflow of this application version finishes.

    Launch has already re-enqueued the workflows a crashed process left pending; this only
    waits for them (and anything else in flight). A failing workflow does not stop the wait.
    Returns ``(completed, failed)`` counts.
    """
    pending = DBOS.list_workflows(
        status=["PENDING", "ENQUEUED"],
        app_version=DBOS.application_version,
        load_input=False,
        load_output=False,
    )
    completed = failed = 0
    for workflow in pending:
        try:
            DBOS.retrieve_workflow(workflow.workflow_id).get_result()
            completed += 1
        except Exception:
            failed += 1
    return completed, failed
