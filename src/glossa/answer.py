"""Answer prompt, structured LLM output and citation verification."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from glossa.domain import Language, ScoredChunk
from glossa.inference.base import Usage

AnswerFormat = Literal["prose", "short"]

NO_CONTEXT_ANSWER: dict[Language, str] = {
    "it": "Non ho trovato informazioni pertinenti nel corpus.",
    "en": "I found no relevant information in the corpus.",
}

CITATIONS_ONLY_IN_FIELD = (
    "Put ids only in the `citations` field, never in the answer text: "
    "the answer is shown to the reader, who sees the citations listed separately."
)

SHORT_ANSWER_NOTE = (
    "Answer with the shortest possible phrase (a name, a date, a number, or yes/no), "
    "without explanation."
)

SYSTEM_PROMPT = (
    "You answer questions using only the context blocks provided by the user. "
    "Each block starts with its id in square brackets, followed by its heading. "
    "Answer in the same language as the question. "
    "Cite the ids of the blocks you actually used in the `citations` field, exactly as written. "
    f"{CITATIONS_ONLY_IN_FIELD} "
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


@dataclass(frozen=True)
class AskResult:
    run_id: str
    answer: str
    citations: list[Citation]
    dropped_citations: list[str]
    retrieved: list[tuple[str, float]]
    usage: Usage
    timings_ms: dict[str, float]
    steps: int = 0
    budget_exhausted: bool = False


def build_messages(
    question: str,
    chunks: list[ScoredChunk],
    note: str | None = None,
    answer_format: AnswerFormat = "prose",
) -> list[dict]:
    context = "\n\n".join(f"[{sc.chunk.id}] {sc.chunk.heading}\n{sc.chunk.text}" for sc in chunks)
    user = f"Question: {question}\n\nContext:\n\n{context}"
    if note:
        user += f"\n\n{note}"
    if answer_format == "short":
        user += f"\n\n{SHORT_ANSWER_NOTE}"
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
