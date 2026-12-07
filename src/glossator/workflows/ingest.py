"""Durable ingestion: fetch → parse → chunk → embed, one checkpointed DBOS step each.

Steps exchange ids, counts and ``Usage`` only; document text stays in Postgres. A process
that dies mid-ingestion is resumed by the next launch from the last completed step.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice
from uuid import UUID

from dbos import DBOS

from glossator.chunking import chunk_sections
from glossator.contextual import CONTEXTUAL, context_windows, contextualize_chunk
from glossator.domain import SectionRef, build_sections, document_id
from glossator.errors import LLMOutputError
from glossator.inference.base import Usage
from glossator.inference.factory import get_chat_model, get_embedder
from glossator.parsing.eurlex import content_fingerprint
from glossator.parsing.references import extract_refs
from glossator.sources.registry import fetch_raw, has_legal_refs, parse_raw
from glossator.store.repository import (
    IndexCounts,
    add_index_cost,
    chunks_missing_context,
    chunks_missing_embedding,
    document_title,
    get_corpus,
    index_counts,
    load_chunks,
    load_raw,
    load_sections,
    replace_chunks,
    replace_sections,
    save_document,
    section_top_keys,
    set_chunk_context,
    set_embeddings,
)
from glossator.workflows.runtime import current_settings, ingest_queue, open_connection


@dataclass(frozen=True)
class IngestReport:
    document_id: str
    sections: int
    refs: int
    chunks: int
    embed_usage: Usage
    skipped: bool
    context_usage: Usage = Usage()


def _enclosing_article(key: str) -> str | None:
    """'art-6/par-1/pt-a' -> 'art-6'; None outside articles (recitals, chapters, annexes)."""
    head = key.split("/", 1)[0]
    return head if head.startswith("art-") else None


@DBOS.step()
def fetch_step(corpus_id: str, source: str) -> tuple[str, bool]:
    """Store the raw source fingerprinted by its parsed content; return (id, changed)."""
    doc_id = document_id(corpus_id, source)
    with open_connection() as conn:
        corpus = get_corpus(conn, corpus_id)
        raw = fetch_raw(source, corpus.language, current_settings().data_dir)
        parsed = parse_raw(source, raw)
        changed = save_document(
            conn, doc_id, corpus_id, source, parsed.title, raw, content_fingerprint(parsed)
        )
    return str(doc_id), changed


@DBOS.step()
def parse_step(document_id: str, source: str) -> tuple[int, int]:
    """Parse the stored raw text into sections and refs; return (sections, refs)."""
    doc_id = UUID(document_id)
    with open_connection() as conn:
        sections = build_sections(doc_id, parse_raw(source, load_raw(conn, doc_id)))
        legal = has_legal_refs(source)
        refs = [
            SectionRef(src_section_id=s.id, raw=r.raw, target_key=r.target_key, external=r.external)
            for s in sections
            for r in (extract_refs(s.text, _enclosing_article(s.key)) if legal else [])
        ]
        replace_sections(conn, doc_id, sections, refs)
    return len(sections), len(refs)


@DBOS.step()
def chunk_step(document_id: str, corpus_id: str, profile: str) -> int:
    """Chunk the stored sections for ``profile`` (embeddings start empty); return the count."""
    doc_id = UUID(document_id)
    with open_connection() as conn:
        corpus = get_corpus(conn, corpus_id)
        chunks = chunk_sections(load_sections(conn, doc_id), corpus_id, corpus.name, profile)
        replace_chunks(conn, doc_id, profile, chunks, corpus.language)
    return len(chunks)


@DBOS.step()
def contextualize_step(document_id: str, corpus_id: str, profile: str) -> Usage:
    """Write a context for each chunk still missing one; each result is saved as it arrives."""
    doc_id = UUID(document_id)
    settings = current_settings()
    chat = get_chat_model(settings)
    usage = Usage()
    with open_connection() as conn:
        language = get_corpus(conn, corpus_id).language
        pending = chunks_missing_context(conn, doc_id, profile)
        if not pending:
            return usage
        windows = context_windows(
            load_chunks(conn, doc_id, profile),
            section_top_keys(conn, doc_id),
            document_title(conn, doc_id),
        )
        todo = iter(pending)
        with ThreadPoolExecutor(settings.context_concurrency) as pool:
            # Keep at most `context_concurrency` calls in flight, so a crash loses at most
            # that many generated-but-unsaved contexts.
            running = {
                pool.submit(contextualize_chunk, chat, windows[c.id], c, language): c
                for c in islice(todo, settings.context_concurrency)
            }
            while running:
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    chunk = running.pop(future)
                    try:
                        context, call_usage = future.result()
                    except LLMOutputError as exc:
                        # Deterministic for this chunk: failing the step would fail it on
                        # every resume and the profile could never complete. Index it
                        # without a context ("" is not NULL, so it is not retried).
                        context = ""
                        call_usage = exc.usage if isinstance(exc.usage, Usage) else Usage()
                    with conn.transaction():
                        # "" (not NULL) when the model returns nothing: not retried forever
                        set_chunk_context(conn, chunk.id, context, language)
                        add_index_cost(conn, doc_id, profile, "context", call_usage)
                    usage += call_usage
                    if nxt := next(todo, None):
                        running[
                            pool.submit(contextualize_chunk, chat, windows[nxt.id], nxt, language)
                        ] = nxt
    return usage


@DBOS.step()
def embed_step(document_id: str, profile: str) -> Usage:
    """Embed the chunks still missing an embedding, batch by batch."""
    doc_id = UUID(document_id)
    settings = current_settings()
    embedder = get_embedder(settings)
    usage = Usage()
    with open_connection() as conn:
        while batch := chunks_missing_embedding(conn, doc_id, profile, settings.embed_batch_size):
            vectors, batch_usage = embedder.embed([c.index_text() for c in batch])
            with conn.transaction():
                set_embeddings(conn, [(c.id, v) for c, v in zip(batch, vectors, strict=True)])
                add_index_cost(conn, doc_id, profile, "embed", batch_usage)
            usage += batch_usage
    return usage


@DBOS.step()
def counts_step(document_id: str, profile: str) -> IndexCounts:
    with open_connection() as conn:
        return index_counts(conn, UUID(document_id), profile)


@DBOS.workflow()
def ingest_document_wf(corpus_id: str, source: str, profile: str = "plain") -> IngestReport:
    # `changed` alone cannot decide: a run that saved new content and then failed
    # leaves an unchanged document with a stale index. The stored counts can.
    doc_id, _changed = fetch_step(corpus_id, source)
    stored = counts_step(doc_id, profile)
    if stored.up_to_date and stored.chunks:
        # Index built from the current content: only embed what is missing (e.g. after a crash).
        missing_context = profile == CONTEXTUAL and stored.missing_contexts > 0
        context_usage = (
            contextualize_step(doc_id, corpus_id, profile) if missing_context else Usage()
        )
        # new contexts clear their chunk's embedding: re-count rather than trust `stored`
        missing_embeddings = (
            counts_step(doc_id, profile).missing_embeddings
            if missing_context
            else stored.missing_embeddings
        )
        usage = embed_step(doc_id, profile) if missing_embeddings else Usage()
        return IngestReport(
            doc_id,
            stored.sections,
            stored.refs,
            stored.chunks,
            usage,
            skipped=not (missing_context or missing_embeddings),
            context_usage=context_usage,
        )
    if stored.up_to_date and stored.sections:
        # Sections are current (built for another profile): re-parsing would cascade-delete
        # the chunks of every profile.
        sections, refs = stored.sections, stored.refs
    else:
        sections, refs = parse_step(doc_id, source)
    chunks = chunk_step(doc_id, corpus_id, profile)
    context_usage = (
        contextualize_step(doc_id, corpus_id, profile) if profile == CONTEXTUAL else Usage()
    )
    usage = embed_step(doc_id, profile)
    return IngestReport(
        doc_id, sections, refs, chunks, usage, skipped=False, context_usage=context_usage
    )


@DBOS.workflow()
def ingest_corpus_wf(
    corpus_id: str, sources: list[str], profile: str = "plain"
) -> list[IngestReport]:
    """Ingest each source as its own workflow on the ingest queue; reports in source order."""
    queue = ingest_queue()
    handles = [queue.enqueue(ingest_document_wf, corpus_id, s, profile) for s in sources]
    return [h.get_result() for h in handles]
