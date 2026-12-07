"""LLM-as-judge: answer correctness against the reference and faithfulness to the sources."""

from pydantic import BaseModel

from glossator.config import Settings
from glossator.eval.datasets import EvalItem
from glossator.inference.base import ChatModel, Usage
from glossator.inference.factory import get_chat_model
from glossator.inference.openai_compat import OpenAIChat

_SYSTEM = (
    "You are a strict evaluator of question answering. The question and the answer may be "
    "written in Italian. Judge two things. "
    "`correct`: true if the answer agrees with the reference answer on the essential facts "
    "(extra detail is fine, contradictions or missing essentials are not). "
    "`faithful`: true if every claim in the answer is supported by the cited sources. "
    "Give a short `rationale`."
)
_NO_SOURCES = (
    "No sources were cited: set `faithful` to false; it will be ignored. Judge `correct` only."
)


class JudgeVerdict(BaseModel):
    correct: bool
    faithful: bool
    rationale: str


def judge_answer(
    chat: ChatModel, item: EvalItem, answer: str, sources: list[tuple[str, str]]
) -> tuple[bool, bool | None, Usage]:
    """Return ``(correct, faithful, usage)``; ``faithful`` is None when there are no sources."""
    if sources:
        rendered = "\n\n".join(f"### {heading}\n{text}" for heading, text in sources)
        sources_block = f"Cited sources:\n{rendered}"
    else:
        sources_block = _NO_SOURCES
    user = (
        f"Question: {item.question}\n\n"
        f"Reference answer: {item.reference_answer}\n\n"
        f"Answer to evaluate: {answer}\n\n"
        f"{sources_block}"
    )
    verdict, usage = chat.complete_json(
        [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}],
        JudgeVerdict,
    )
    return verdict.correct, (verdict.faithful if sources else None), usage


def get_judge_model(settings: Settings) -> ChatModel:
    if settings.chat_factory:
        return get_chat_model(settings)
    return OpenAIChat(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.eval_judge_model or settings.llm_model,
        timeout_s=settings.llm_timeout_s,
    )
