"""glossator command line."""

import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import psycopg
import typer
from dbos import DBOS, SetWorkflowID
from pydantic import TypeAdapter, ValidationError
from sqlalchemy.exc import ProgrammingError

from glossator.config import get_settings
from glossator.db.connection import connect
from glossator.db.migrate import check_embed_dim, migrate
from glossator.domain import Corpus
from glossator.errors import ConfigError, GlossatorError, NotFoundError
from glossator.runs import TERMINAL, RunStep, follow_run, get_run, list_runs, open_client
from glossator.store.repository import get_corpus, upsert_corpus
from glossator.strategies.base import AskRequest
from glossator.workflows.ask import AskResult, ask_wf
from glossator.workflows.ingest import ingest_corpus_wf
from glossator.workflows.runtime import (
    dbos_session,
    init_dbos,
    shutdown_dbos,
    wait_for_pending_workflows,
)

app = typer.Typer(no_args_is_help=True, add_completion=False)
db_app = typer.Typer(no_args_is_help=True, help="Database schema commands.")
corpus_app = typer.Typer(no_args_is_help=True, help="Corpus commands.")
app.add_typer(db_app, name="db")
runs_app = typer.Typer(no_args_is_help=True, help="Inspect and recover runs.")
app.add_typer(corpus_app, name="corpus")
app.add_typer(runs_app, name="runs")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation datasets and runs.")
app.add_typer(eval_app, name="eval")


@app.callback()
def main() -> None:
    """glossator: durable agentic RAG over EU legal acts."""


@contextmanager
def clean_errors() -> Iterator[None]:
    """Turn expected failures into a one-line message on stderr, without a traceback.

    ``GlossatorError`` exits with 2; an unreachable database exits with 1. Anything else is a
    bug and keeps its traceback.
    """
    try:
        yield
    except GlossatorError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
        )
        typer.echo(f"error: invalid configuration or input: {details}", err=True)
        raise typer.Exit(2) from None
    except psycopg.errors.UndefinedTable:
        typer.echo("error: the database schema is missing: run `glossator db init` first", err=True)
        raise typer.Exit(2) from None
    except psycopg.OperationalError as exc:
        typer.echo(f"error: database unavailable: {str(exc).strip()}", err=True)
        raise typer.Exit(1) from None


@db_app.command("init")
def db_init() -> None:
    """Create or upgrade the schema and check EMBED_DIM against it."""
    with clean_errors():
        settings = get_settings()
        with connect(settings) as conn:
            migrate(conn, settings.embed_dim)
            check_embed_dim(conn, settings.embed_dim)
    typer.echo(f"database ready (embedding dimension {settings.embed_dim})")


@corpus_app.command("create")
def corpus_create(
    corpus_id: Annotated[str, typer.Argument(help="Corpus id, e.g. 'gdpr'.")],
    name: Annotated[str, typer.Option(help="Display name.")],
    lang: Annotated[Literal["it", "en"], typer.Option(help="Corpus language.")],
) -> None:
    """Create a corpus, or update its name and language."""
    with clean_errors():
        with connect(get_settings()) as conn:
            conn.autocommit = True
            upsert_corpus(conn, Corpus(id=corpus_id, name=name, language=lang))
    typer.echo(f"corpus {corpus_id!r} ready")


@app.command()
def ingest(
    corpus_id: Annotated[str | None, typer.Argument(help="Corpus to ingest into.")] = None,
    sources: Annotated[
        list[str] | None,
        typer.Argument(help="Sources: 'eurlex:<CELEX>', 'file:<path>' or 'hotpotqa:<n>'."),
    ] = None,
    profile: Annotated[
        Literal["plain", "contextual"], typer.Option(help="Index profile.")
    ] = "plain",
    recover_only: Annotated[
        bool, typer.Option("--recover-only", help="Only finish workflows left pending.")
    ] = False,
) -> None:
    """Ingest sources into a corpus, or finish ingestions interrupted by a crash."""
    if recover_only and (corpus_id or sources):
        raise typer.BadParameter("--recover-only takes no corpus or sources")
    if not recover_only and not (corpus_id and sources):
        raise typer.BadParameter("give a corpus id and at least one source")

    with clean_errors():
        with dbos_session(get_settings()):
            if recover_only:
                _recover()
                return
            reports = ingest_corpus_wf(corpus_id, sources, profile)
    for source, r in zip(sources, reports, strict=True):
        typer.echo(
            f"{source}: {r.sections} sections, {r.refs} refs, {r.chunks} chunks, "
            f"{r.embed_usage.prompt_tokens} embedding tokens"
            + (
                f", {r.context_usage.prompt_tokens}/{r.context_usage.completion_tokens}"
                " context tokens"
                if r.context_usage.calls > 0
                else ""
            )
            + (" (skipped: unchanged)" if r.skipped else "")
        )


def _recover() -> None:
    """Wait for the workflows launch re-enqueued; exit 1 if any failed. DBOS must be running."""
    completed, failed = wait_for_pending_workflows()
    typer.echo(f"recovered workflows: {completed} completed, {failed} failed")
    if failed:
        raise typer.Exit(1)


@app.command()
def ask(
    corpus_id: Annotated[str, typer.Argument(help="Corpus to query.")],
    question: Annotated[str, typer.Argument(help="The question.")],
    strategy: Annotated[
        Literal["auto", "hybrid", "hybrid+rerank", "dense", "agentic", "long-context"],
        typer.Option(
            help="Retrieval strategy; auto searches, then hands the results to the agent "
            "only when they are not enough; long-context sends the whole corpus in one call."
        ),
    ] = "auto",
    profile: Annotated[
        Literal["plain", "contextual"],
        typer.Option(help="Index profile to search."),
    ] = "plain",
    top_k: Annotated[int, typer.Option(min=1, help="Chunks to retrieve.")] = 8,
    max_steps: Annotated[
        int, typer.Option(min=1, max=30, help="Agentic: maximum model turns.")
    ] = 8,
    max_tokens: Annotated[
        int, typer.Option(min=1000, help="Agentic: token budget for the run.")
    ] = 100_000,
    as_json: Annotated[bool, typer.Option("--json", help="Print the result as JSON.")] = False,
) -> None:
    """Answer a question from a corpus, with verified citations."""
    with clean_errors():
        request = AskRequest(
            question=question,
            corpus_id=corpus_id,
            strategy=strategy,
            profile=profile,
            top_k=top_k,
            max_steps=max_steps,
            max_tokens=max_tokens,
        )
        settings = get_settings()
        with connect(settings) as conn:
            get_corpus(conn, corpus_id)  # unknown corpus: fail before any run exists
        with dbos_session(settings):
            handle = DBOS.start_workflow(ask_wf, request)
            typer.echo(f"run {handle.workflow_id}", err=True)
            for step in follow_run(DBOS, handle.workflow_id):
                typer.echo(_step_line(step), err=True)
            result = handle.get_result()
    if as_json:
        typer.echo(TypeAdapter(AskResult).dump_json(result).decode())
        return
    typer.echo(format_result(result))


def _step_line(step: RunStep) -> str:
    ms = f" ({step.latency_ms:.0f} ms)" if step.latency_ms is not None else ""
    return f"  [{step.index}] {step.summary}{ms}"


@runs_app.command("list")
def runs_list(
    limit: Annotated[int, typer.Option(min=1, help="Number of runs to show.")] = 20,
    as_json: Annotated[bool, typer.Option("--json", help="Print the runs as JSON.")] = False,
) -> None:
    """List recent ask runs, newest first."""
    with clean_errors():
        with open_client(get_settings()) as client:
            try:
                runs = list_runs(client, limit)
            except ProgrammingError as exc:
                if not isinstance(exc.orig, psycopg.errors.UndefinedTable):
                    raise
                runs = []  # no workflow has ever run on this database
    if as_json:
        typer.echo(json.dumps([r.model_dump(mode="json") for r in runs], ensure_ascii=False))
        return
    for r in runs:
        tokens = f"{r.usage.prompt_tokens}/{r.usage.completion_tokens}" if r.usage else "-"
        question = r.question if len(r.question) <= 60 else r.question[:59] + "…"
        created = r.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S")
        typer.echo(
            f"{created}  {r.status:<9}  {r.strategy:<8}  {r.corpus_id}  {tokens}  "
            f"{r.run_id}  {question}"
        )


@runs_app.command("show")
def runs_show(
    run_id: Annotated[str, typer.Argument(help="Run id (printed by `glossator ask`).")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the run as JSON.")] = False,
) -> None:
    """Show a run: request, steps and result. Does not resume it."""
    with clean_errors():
        with open_client(get_settings()) as client:
            try:
                run = get_run(client, run_id)
            except ProgrammingError as exc:
                if not isinstance(exc.orig, psycopg.errors.UndefinedTable):
                    raise
                raise NotFoundError(f"run {run_id!r} not found") from None
    if as_json:
        typer.echo(json.dumps(run.model_dump(mode="json"), ensure_ascii=False))
        return
    req = run.request
    created = run.created_at.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    typer.echo(f"question: {req.question}")
    typer.echo(f"corpus: {req.corpus_id}  strategy: {req.strategy}  status: {run.status}")
    typer.echo(f"created: {created}  run: {run.run_id}")
    typer.echo("")
    for step in run.steps:
        extras = []
        if step.usage:
            extras.append(f"{step.usage.prompt_tokens}/{step.usage.completion_tokens} tokens")
        if step.latency_ms is not None:
            extras.append(f"{step.latency_ms:.0f} ms")
        suffix = f" ({', '.join(extras)})" if extras else ""
        mark = "" if step.ok else " [failed]"
        typer.echo(f"  [{step.index}] {step.summary}{mark}{suffix}")
    typer.echo("")
    if run.result:
        typer.echo(format_result(run.result))
    elif run.error:
        typer.echo(f"error: {run.error}")
    else:
        typer.echo(f"no result yet (status {run.status})")


@runs_app.command("recover")
def runs_recover() -> None:
    """Finish runs and ingestions left pending by a crash (same as ingest --recover-only)."""
    with clean_errors():
        with dbos_session(get_settings()):
            _recover()


@eval_app.command("draft")
def eval_draft(
    corpus_id: Annotated[str, typer.Argument(help="Corpus to draft questions from.")],
    n: Annotated[int, typer.Option(min=1, help="Number of questions.")] = 30,
    seed: Annotated[int, typer.Option(help="Seed of the random choice of sections.")] = 0,
    out: Annotated[Path, typer.Option(help="JSONL file to write.")] = Path("draft.jsonl"),
) -> None:
    """Draft candidate evaluation questions with the LLM; review each one by hand."""
    from glossator.eval.draft import draft_questions
    from glossator.inference.factory import get_chat_model

    with clean_errors():
        settings = get_settings()
        with connect(settings) as conn:
            items = draft_questions(
                conn, get_chat_model(settings), get_corpus(conn, corpus_id), n, seed
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(i.model_dump_json() + "\n" for i in items), encoding="utf-8")
    typer.echo(f"wrote {len(items)} draft questions to {out}: review each one before using it")


EVAL_POLL_S = 2.0


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "eval"


@eval_app.command("run")
def eval_run(
    dataset_spec: Annotated[
        str, typer.Argument(metavar="DATASET", help="'hotpotqa:<n>' or 'file:<path>' (JSONL).")
    ],
    corpus_id: Annotated[
        str | None,
        typer.Option("--corpus", help="Corpus of the questions (required for hotpotqa)."),
    ] = None,
    strategies: Annotated[
        list[str] | None,
        typer.Option(
            "--strategy", help="Strategy to evaluate (repeatable; default: all but long-context)."
        ),
    ] = None,
    profiles: Annotated[
        list[str] | None,
        typer.Option("--profile", help="Index profile to evaluate (repeatable; default: plain)."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option(
            help="Eval id; the same id resumes or reports that eval instead of rerunning it."
        ),
    ] = None,
    top_k: Annotated[int, typer.Option(min=1, help="Chunks to retrieve.")] = 8,
    max_steps: Annotated[
        int, typer.Option(min=1, max=30, help="Agentic: maximum model turns.")
    ] = 8,
    max_tokens: Annotated[
        int, typer.Option(min=1000, help="Agentic: token budget for each run.")
    ] = 100_000,
    skip: Annotated[
        int, typer.Option(min=0, help="Leave out the first N questions of the dataset.")
    ] = 0,
) -> None:
    """Run every question with each strategy and profile as a durable eval, and score it."""
    from glossator.eval.datasets import items_digest, load_dataset, validate_dataset
    from glossator.eval.store import count_results, save_eval_run
    from glossator.eval.workflow import DEFAULT_STRATEGIES, EvalConfig, ask_requests, eval_wf
    from glossator.store.repository import corpus_profile_chunks, corpus_profile_incomplete

    with clean_errors():
        settings = get_settings()
        dataset = load_dataset(dataset_spec, corpus_id, settings.data_dir)
        if skip:
            dataset = dataset.model_copy(update={"items": dataset.items[skip:]})
            if not dataset.items:
                raise ConfigError(f"--skip {skip} leaves no question in {dataset.name}")
        eval_id = name or f"{_slug(dataset.name)}-{datetime.now():%Y%m%d-%H%M%S}"
        config = EvalConfig(
            eval_id=eval_id,
            dataset=dataset.name,
            kind=dataset.kind,
            strategies=strategies or list(DEFAULT_STRATEGIES),
            profiles=profiles or ["plain"],
            top_k=top_k,
            max_steps=max_steps,
            max_tokens=max_tokens,
            items_sha256=items_digest(dataset.items),
        )
        # Everything that can be checked is checked before any run exists.
        ask_requests(config, dataset.items)
        with connect(settings) as conn:
            conn.autocommit = True
            validate_dataset(conn, dataset)
            for corpus in dict.fromkeys(i.corpus_id for i in dataset.items):
                for profile in config.profiles:
                    if corpus_profile_chunks(conn, corpus, profile) == 0:
                        raise ConfigError(
                            f"corpus {corpus!r} has no chunks for profile {profile!r}: "
                            f"run glossator ingest {corpus} <sources> --profile {profile}"
                        )
                    if corpus_profile_incomplete(conn, corpus, profile):
                        raise ConfigError(
                            f"corpus {corpus!r} is only partly indexed for profile {profile!r} "
                            "(chunks without an embedding or context): finish it with "
                            "glossator ingest --recover-only, or ingest again with "
                            f"--profile {profile}"
                        )
            save_eval_run(
                conn, eval_id, config.dataset, config.kind, config.model_dump(exclude={"eval_id"})
            )
        total = len(dataset.items) * len(config.strategies) * len(config.profiles)
        with dbos_session(settings):
            with SetWorkflowID(eval_id):
                handle = DBOS.start_workflow(eval_wf, config, dataset.items)
            typer.echo(f"eval {eval_id}", err=True)
            _ensure_resumable(eval_id, handle.get_status())
            while handle.get_status().status not in TERMINAL:
                time.sleep(EVAL_POLL_S)
                with connect(settings) as conn:
                    typer.echo(f"  scored {count_results(conn, eval_id)}/{total}", err=True)
            summary = handle.get_result()
    unjudged = f", {summary.unjudged} unjudged" if summary.unjudged else ""
    typer.echo(
        f"eval {eval_id}: {summary.runs} runs, {summary.failed} failed{unjudged}; "
        f"see glossator eval report {eval_id}"
    )


def _ensure_resumable(eval_id: str, status) -> None:
    """Refuse to wait for an unfinished eval that another glossator version started.

    ``runs recover`` only resumes workflows of the current version, so nothing would ever
    finish it and the wait would never end.
    """
    if status.status not in TERMINAL and status.app_version != DBOS.application_version:
        raise ConfigError(
            f"eval {eval_id} was started by another glossator version and cannot be resumed; "
            "use a new --name"
        )


@eval_app.command("report")
def eval_report(
    eval_ids: Annotated[
        list[str] | None,
        typer.Argument(metavar="[EVAL_ID]...", help="Evals to report (default: the latest)."),
    ] = None,
    price_in: Annotated[
        float | None, typer.Option("--price-in", min=0, help="USD per million input tokens.")
    ] = None,
    price_out: Annotated[
        float | None, typer.Option("--price-out", min=0, help="USD per million output tokens.")
    ] = None,
    out: Annotated[Path | None, typer.Option(help="Write the markdown here too.")] = None,
) -> None:
    """Print a markdown report of one or more evals."""
    from glossator.eval.report import Prices, aggregate, render_markdown, router_rows
    from glossator.eval.store import list_evals, load_results
    from glossator.store.repository import corpus_index_costs

    if (price_in is None) != (price_out is None):
        raise typer.BadParameter("--price-in and --price-out go together", param_hint="--price-in")
    prices = Prices(input_per_m=price_in, output_per_m=price_out) if price_in is not None else None
    with clean_errors():
        with connect(get_settings()) as conn:
            evals = list_evals(conn)
            if not eval_ids:
                if not evals:
                    raise NotFoundError("no evals yet: run glossator eval run first")
                eval_ids = [evals[0][0]]
            datasets = {i: d for i, d, _, _ in evals}
            for eval_id in eval_ids:
                if eval_id not in datasets:
                    raise NotFoundError(f"eval {eval_id!r} not found")
            rows = load_results(conn, eval_ids)
            costs: dict[tuple[str, str], dict] = {}
            for corpus in dict.fromkeys(r.corpus_id for r in rows):
                for profile, kinds in corpus_index_costs(conn, corpus).items():
                    costs[(corpus, profile)] = kinds
    markdown = render_markdown(
        aggregate(rows, datasets), costs, prices, router_rows(rows, datasets)
    )
    typer.echo(markdown, nl=False)
    if out:
        out.write_text(markdown, encoding="utf-8")


@eval_app.command("list")
def eval_list() -> None:
    """List evals, newest first."""
    from glossator.eval.store import list_evals

    with clean_errors():
        with connect(get_settings()) as conn:
            evals = list_evals(conn)
    for eval_id, dataset, created, n in evals:
        typer.echo(f"{created.astimezone():%Y-%m-%d %H:%M:%S}  {eval_id}  {dataset}  {n}")


@app.command()
def mcp() -> None:
    """Serve ask, search and list_corpora as an MCP server over stdio."""
    from glossator.mcp_server import build_mcp

    with clean_errors():
        settings = get_settings()
        init_dbos(settings)
        try:
            build_mcp(settings).run(transport="stdio", show_banner=False)
        finally:
            shutdown_dbos()


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port to listen on.")] = 8000,
) -> None:
    """Serve the HTTP API and the web UI (ask, runs, SSE, /ui/). No auth: keep it local."""
    import uvicorn

    from glossator.http_api import create_app

    with clean_errors():
        settings = get_settings()
        # DBOS must launch outside uvicorn's event loop (register_queue refuses to run
        # inside one); the app's lifespan then finds it already running.
        with dbos_session(settings):
            uvicorn.run(create_app(settings), host=host, port=port)


def format_result(result: AskResult) -> str:
    lines = [f"route: {result.route.route} — {result.route.reason}", ""] if result.route else []
    lines += [result.answer, ""]
    if result.citations:
        lines.append("Citations:")
        lines += [f"  {i}. {c.heading} [{c.chunk_id}]" for i, c in enumerate(result.citations, 1)]
        lines.append("")
    if result.dropped_citations:
        lines.append("Dropped citations (not in the retrieved context):")
        lines += [f"  - {c}" for c in result.dropped_citations]
        lines.append("")
    if result.budget_exhausted:
        lines.append("note: budget exhausted, the answer may be incomplete")
        lines.append("")
    u = result.usage
    timings = "  ".join(f"{k}: {v:.0f} ms" for k, v in result.timings_ms.items())
    lines.append(f"run: {result.run_id}  steps: {result.steps}")
    lines.append(
        f"tokens: {u.prompt_tokens}/{u.completion_tokens}  calls: {u.calls}"
        + (f"  {timings}" if timings else "")
    )
    return "\n".join(lines)
