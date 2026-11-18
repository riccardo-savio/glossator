"""kiwi command line."""

from typing import Annotated

import typer

from kiwi.config import get_settings
from kiwi.errors import KiwiError
from kiwi.workflows.ingest import ingest_corpus_wf
from kiwi.workflows.runtime import dbos_session, wait_for_pending_workflows

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """kiwi: durable agentic RAG over EU legal acts."""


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

    try:
        with dbos_session(get_settings()):
            if recover_only:
                typer.echo(f"recovered {wait_for_pending_workflows()} workflow(s)")
                return
            reports = ingest_corpus_wf(corpus_id, sources, profile)
            for source, r in zip(sources, reports, strict=True):
                typer.echo(
                    f"{source}: {r.sections} sections, {r.refs} refs, {r.chunks} chunks, "
                    f"{r.embed_usage.prompt_tokens} embedding tokens"
                    + (" (skipped: unchanged)" if r.skipped else "")
                )
    except KiwiError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None
