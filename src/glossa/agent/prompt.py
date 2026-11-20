"""Prompts for the agentic strategy."""

from glossa.answer import CITATIONS_ONLY_IN_FIELD, SHORT_ANSWER_NOTE, AnswerFormat
from glossa.domain import Corpus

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
        {"role": "user", "content": f"Question: {question}"},
    ]
