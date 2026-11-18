"""kiwi command line."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Literal

import psycopg
import typer
from pydantic import TypeAdapter, ValidationError

from kiwi.config import get_settings
from kiwi.db.connection import connect
from kiwi.db.migrate import check_embed_dim, migrate
from kiwi.domain import Corpus
from kiwi.errors import KiwiError
from kiwi.store.repository import upsert_corpus
from kiwi.strategies.base import AskRequest
from kiwi.workflows.ask import AskResult, ask_wf
from kiwi.workflows.ingest import ingest_corpus_wf
from kiwi.workflows.runtime import dbos_session, wait_for_pending_workflows

app = typer.Typer(no_args_is_help=True, add_completion=False)
db_app = typer.Typer(no_args_is_help=True, help="Database schema commands.")
corpus_app = typer.Typer(no_args_is_help=True, help="Corpus commands.")
app.add_typer(db_app, name="db")
app.add_typer(corpus_app, name="corpus")


@app.callback()
def main() -> None:
    """kiwi: durable agentic RAG over EU legal acts."""


@contextmanager
def clean_errors() -> Iterator[None]:
    """Turn expected failures into a one-line message on stderr, without a traceback.

    ``KiwiError`` exits with 2; an unreachable database exits with 1. Anything else is a
    bug and keeps its traceback.
    """
    try:
        yield
    except KiwiError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
        )
        typer.echo(f"error: invalid configuration or input: {details}", err=True)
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
        list[str] | None, typer.Argument(help="Sources: 'eurlex:<CELEX>' or 'file:<path>'.")
    ] = None,
    profile: Annotated[str, typer.Option(help="Index profile.")] = "plain",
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
                completed, failed = wait_for_pending_workflows()
                typer.echo(f"recovered workflows: {completed} completed, {failed} failed")
                if failed:
                    raise typer.Exit(1)
                return
            reports = ingest_corpus_wf(corpus_id, sources, profile)
    for source, r in zip(sources, reports, strict=True):
        typer.echo(
            f"{source}: {r.sections} sections, {r.refs} refs, {r.chunks} chunks, "
            f"{r.embed_usage.prompt_tokens} embedding tokens"
            + (" (skipped: unchanged)" if r.skipped else "")
        )


@app.command()
def ask(
    corpus_id: Annotated[str, typer.Argument(help="Corpus to query.")],
    question: Annotated[str, typer.Argument(help="The question.")],
    strategy: Annotated[
        Literal["hybrid", "dense"], typer.Option(help="Retrieval strategy.")
    ] = "hybrid",
    top_k: Annotated[int, typer.Option(min=1, help="Chunks to retrieve.")] = 8,
    as_json: Annotated[bool, typer.Option("--json", help="Print the result as JSON.")] = False,
) -> None:
    """Answer a question from a corpus, with verified citations."""
    with clean_errors():
        request = AskRequest(question=question, corpus_id=corpus_id, strategy=strategy, top_k=top_k)
        with dbos_session(get_settings()):
            result = ask_wf(request)
    if as_json:
        typer.echo(TypeAdapter(AskResult).dump_json(result).decode())
        return
    typer.echo(format_result(result))


def format_result(result: AskResult) -> str:
    lines = [result.answer, ""]
    if result.citations:
        lines.append("Citations:")
        lines += [f"  {i}. {c.heading} [{c.chunk_id}]" for i, c in enumerate(result.citations, 1)]
        lines.append("")
    if result.dropped_citations:
        lines.append("Dropped citations (not in the retrieved context):")
        lines += [f"  - {c}" for c in result.dropped_citations]
        lines.append("")
    u, t = result.usage, result.timings_ms
    lines.append(
        f"tokens: {u.prompt_tokens}/{u.completion_tokens}  calls: {u.calls}  "
        f"retrieve: {t.get('retrieve', 0):.0f} ms  generate: {t.get('generate', 0):.0f} ms"
    )
    return "\n".join(lines)
