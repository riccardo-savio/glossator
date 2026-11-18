"""Answer prompt, structured LLM output and citation verification."""

from pydantic import BaseModel

from kiwi.domain import Language, ScoredChunk

NO_CONTEXT_ANSWER: dict[Language, str] = {
    "it": "Non ho trovato informazioni pertinenti nel corpus.",
    "en": "I found no relevant information in the corpus.",
}

SYSTEM_PROMPT = (
    "You answer questions using only the context blocks provided by the user. "
    "Each block starts with its id in square brackets, followed by its heading. "
    "Answer in the same language as the question. "
    "Cite the ids of the blocks you actually used in the `citations` field, exactly as written. "
    "If the context is not sufficient to answer, say so instead of guessing. "
    'Reply with a JSON object: {"answer": string, "citations": [block ids]}.'
)


class RawAnswer(BaseModel):
    """Structured output requested from the LLM."""

    answer: str
    citations: list[str]


class Citation(BaseModel):
    chunk_id: str
    heading: str


def build_messages(question: str, chunks: list[ScoredChunk]) -> list[dict]:
    context = "\n\n".join(f"[{sc.chunk.id}] {sc.chunk.heading}\n{sc.chunk.text}" for sc in chunks)
    user = f"Question: {question}\n\nContext:\n\n{context}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def validate_citations(
    raw: RawAnswer, chunks: list[ScoredChunk]
) -> tuple[list[Citation], list[str]]:
    """Split the LLM's citations into (valid, dropped).

    Valid ones refer to a retrieved chunk; they keep the LLM's order and appear once.
    Dropped ones are ids the LLM invented (also deduplicated).
    """
    headings = {str(sc.chunk.id): sc.chunk.heading for sc in chunks}
    valid: list[Citation] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for raw_id in raw.citations:
        cid = raw_id.strip().strip("[]").strip().lower()
        if cid in seen:
            continue
        seen.add(cid)
        if cid in headings:
            valid.append(Citation(chunk_id=cid, heading=headings[cid]))
        else:
            dropped.append(raw_id)
    return valid, dropped
