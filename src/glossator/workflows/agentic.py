"""The agentic strategy: a tool-calling loop where every model turn and tool call is a step.

``run_agentic`` runs in the body of ``ask_wf``. It branches only on step outputs, so after a
crash DBOS replays the completed steps from their checkpoints (no repeated LLM call) and
resumes at the first unfinished one.
"""

import json
import time

from dbos import DBOS
from pydantic import BaseModel, ValidationError, field_validator

from glossator.agent.prompt import BUDGET_NOTE, NUDGE, build_agent_messages
from glossator.agent.tools import TOOL_SPECS, ToolOutcome, execute_tool, tool_names
from glossator.answer import (
    NO_CONTEXT_ANSWER,
    AnswerFormat,
    AskResult,
    RawAnswer,
    build_messages,
    validate_citations,
)
from glossator.domain import Corpus, ScoredChunk
from glossator.errors import LLMOutputError
from glossator.inference.base import AssistantTurn, ToolCall, Usage, tool_message
from glossator.inference.factory import get_chat_model, get_embedder
from glossator.store.repository import get_corpus
from glossator.store.sections import corpus_has_references
from glossator.strategies.base import AskRequest
from glossator.telemetry import genai_span
from glossator.workflows.runtime import current_settings, open_connection

FINALIZE_MAX_CHUNKS = 20  # context blocks sent to the budget-exhausted answer
ANSWER_ERROR = "error: answer needs `text` and `citations` (list of chunk ids)"


class TurnRecord(BaseModel):
    turn: AssistantTurn
    usage: Usage
    latency_ms: float


class AnswerArgs(BaseModel):
    text: str
    citations: list[str]

    @field_validator("text")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


@DBOS.step()
def capabilities_step(corpus_id: str) -> list[str]:
    """Tools available for this corpus (``follow_reference`` only if it has references)."""
    with open_connection() as conn:
        return tool_names(corpus_has_references(conn, corpus_id))


@DBOS.step()
def agent_turn_step(messages: list[dict], tools: list[str]) -> TurnRecord:
    """One model turn with the given tools."""
    chat = get_chat_model(current_settings())
    start = time.perf_counter()
    turn, usage = chat.complete_tools(messages, [TOOL_SPECS[n] for n in tools])
    return TurnRecord(turn=turn, usage=usage, latency_ms=(time.perf_counter() - start) * 1000)


@DBOS.step()
def tool_step(req: AskRequest, call: ToolCall, tools: list[str]) -> ToolOutcome:
    """Execute one tool call; input mistakes come back as an ``error: `` outcome."""
    settings = current_settings()
    attributes = {"gen_ai.tool.name": call.name, "gen_ai.tool.call.id": call.id}
    with genai_span("execute_tool", call.name, attributes), open_connection() as conn:
        corpus = get_corpus(conn, req.corpus_id)
        return execute_tool(conn, call, corpus, req.profile, get_embedder(settings), tools)


@DBOS.step()
def finalize_step(
    question: str, chunks: list[ScoredChunk], answer_format: AnswerFormat
) -> tuple[RawAnswer, Usage, float]:
    """Budget exhausted: one plain answer from the chunks seen so far."""
    chat = get_chat_model(current_settings())
    start = time.perf_counter()
    raw, usage = chat.complete_json(
        build_messages(question, chunks, BUDGET_NOTE, answer_format), RawAnswer
    )
    return raw, usage, (time.perf_counter() - start) * 1000


def _parse_answer(call: ToolCall) -> AnswerArgs | None:
    try:
        return AnswerArgs.model_validate(json.loads(call.arguments))
    except (json.JSONDecodeError, ValidationError):
        return None


def finalize_context(seen: dict[str, ScoredChunk]) -> list[ScoredChunk]:
    """The first ``FINALIZE_MAX_CHUNKS`` seen chunks, in first-appearance order."""
    return list(seen.values())[:FINALIZE_MAX_CHUNKS]


def run_agentic(
    req: AskRequest, corpus: Corpus, run_id: str, seed: list[ScoredChunk] | None = None
) -> AskResult:
    """Run the agent; ``seed`` (chunks of an earlier search) is shown first and citable."""
    seed = seed or []
    tools = capabilities_step(corpus.id)
    messages = build_agent_messages(
        req.question, corpus, tools, req.max_steps, req.answer_format, seed
    )
    seen: dict[str, ScoredChunk] = {str(sc.chunk.id): sc for sc in seed}
    read: dict[str, list[str]] = {}  # section id read -> chunk ids it showed
    usage = Usage()
    llm_usage = Usage()  # agent turns only: what the token budget measures
    llm_ms = tools_ms = 0.0
    turns = 0
    nudged = False

    def result(answer: str, raw: RawAnswer | None, exhausted: bool) -> AskResult:
        citations, dropped = (
            validate_citations(raw, list(seen.values()), read) if raw is not None else ([], [])
        )
        return AskResult(
            run_id=run_id,
            answer=answer,
            citations=citations,
            dropped_citations=dropped,
            retrieved=[(cid, sc.score) for cid, sc in seen.items()],
            usage=usage,
            timings_ms={"llm": llm_ms, "tools": tools_ms},
            steps=turns,
            budget_exhausted=exhausted,
        )

    while turns < req.max_steps and (
        llm_usage.prompt_tokens + llm_usage.completion_tokens < req.max_tokens
    ):
        rec = agent_turn_step(messages, tools)
        turns += 1
        usage += rec.usage
        llm_usage += rec.usage
        llm_ms += rec.latency_ms
        messages.append(rec.turn.to_message())
        calls = rec.turn.tool_calls
        if not calls:
            if nudged:
                raise LLMOutputError(
                    "model returned no tool call twice; "
                    "the agentic strategy needs a chat model with tool calling"
                )
            nudged = True
            messages.append({"role": "user", "content": NUDGE})
            continue
        nudged = False
        answer_call = next((c for c in calls if c.name == "answer"), None)
        args = _parse_answer(answer_call) if answer_call else None
        if args is not None:
            raw = RawAnswer(answer=args.text, citations=args.citations)
            return result(args.text, raw, False)
        for call in calls:
            if call.name == "answer":
                messages.append(tool_message(call.id, ANSWER_ERROR))
                continue
            out = tool_step(req, call, tools)
            for sc in out.chunks:
                seen.setdefault(str(sc.chunk.id), sc)
            if out.section_id is not None:
                read.setdefault(out.section_id, []).extend(str(sc.chunk.id) for sc in out.chunks)
            usage += out.usage
            tools_ms += out.latency_ms
            messages.append(tool_message(call.id, out.content))

    if not seen:
        return result(NO_CONTEXT_ANSWER[corpus.language], None, True)
    raw, final_usage, final_ms = finalize_step(
        req.question, finalize_context(seen), req.answer_format
    )
    usage += final_usage
    llm_ms += final_ms
    return result(raw.answer, raw, True)
