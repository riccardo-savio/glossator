"""Prompts for the agentic strategy."""

from glossator.agent.tools import format_chunk_block
from glossator.answer import CITATIONS_ONLY_IN_FIELD, SHORT_ANSWER_NOTE, AnswerFormat
from glossator.domain import Corpus, ScoredChunk

NUDGE = "You must call one of the tools. Call `answer` when you are ready."

BUDGET_NOTE = (
    "The research budget is exhausted: answer now using only the context above, "
    "and state clearly that the answer may be incomplete."
)


def build_agent_messages(
    question: str,
    corpus: Corpus,
    tools: list[str],
    max_steps: int,
    answer_format: AnswerFormat = "prose",
    seed: list[ScoredChunk] | tuple[ScoredChunk, ...] = (),
) -> list[dict]:
    lines = [
        f'You answer questions about the document collection "{corpus.name}".',
        "Use the tools to gather evidence: search the collection, and read whole sections "
        "with `read_section` when a snippet is not enough.",
    ]
    if "follow_reference" in tools:
        lines.append(
            "When the text cites other articles, follow those cross-references "
            "with `follow_reference`."
        )
    lines.append(
        "When you have enough evidence, call `answer` exactly once, in the same language "
        "as the question, citing the chunk ids ([chunk_id]) that appeared in tool results."
    )
    lines.append(
        "State only what is supported by the tool results: if a cited text points to a "
        "section you have not read, read it or leave that detail out."
    )
    lines.append(CITATIONS_ONLY_IN_FIELD)
    if answer_format == "short":
        lines.append(f"The text of `answer` must follow this rule: {SHORT_ANSWER_NOTE}")
    lines.append(f"You have at most {max_steps} turns.")
    return [
        {"role": "system", "content": " ".join(lines)},
        {"role": "user", "content": _user_message(question, seed)},
    ]


SEED_INTRO = (
    "Results of a first search for the question, as short excerpts: cite them like tool "
    "results, read a whole section with `read_section` when an excerpt is not enough, and "
    "search further only for what they do not cover."
)
SEED_EXCERPT_CHARS = 500


def _user_message(question: str, seed: list[ScoredChunk] | tuple[ScoredChunk, ...]) -> str:
    if not seed:
        return f"Question: {question}"
    blocks = "\n\n".join(format_chunk_block(sc, SEED_EXCERPT_CHARS) for sc in seed)
    return f"Question: {question}\n\n{SEED_INTRO}\n\n{blocks}"
