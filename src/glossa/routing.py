"""The router of the ``auto`` strategy: answer from the search results, or hand them to the agent.

Two backends share one contract (``Router.decide``): ``ChatRouter`` asks a chat model for a
route and a one-sentence reason; ``SystemOneRouter`` asks a System One classification
endpoint typed questions and routes on the probability of ``agent``. Endpoint failures raise
``InferenceError`` and unusable output ``LLMOutputError``; the workflow turns both into a route
to the agent.
"""

import json
import time
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel

from glossa.domain import Language
from glossa.errors import InferenceError, LLMOutputError
from glossa.inference.base import ChatModel, Usage

Route = Literal["answer", "agent"]
ROUTE_FALLBACK: Route = "agent"
MAX_UNCOVERED = 10
EXCERPT_CHARS = 300  # text of each result the router sees, after its heading

_LANGUAGE_NAMES: dict[Language, str] = {"it": "Italian", "en": "English"}


class RouteSignals(BaseModel):
    """What the router sees besides the question: result headings and uncovered references."""

    headings: list[str]
    uncovered: list[str]
    excerpts: list[str] = []  # opening text of each result, same order as ``headings``


class RouteInfo(BaseModel):
    """A routing decision, why it was taken and what it cost."""

    route: Route
    reason: str
    p_agent: float | None = None
    usage: Usage = Usage()
    latency_ms: float = 0.0


class Router(Protocol):
    def decide(self, question: str, signals: RouteSignals, language: Language) -> RouteInfo: ...


def _evidence(question: str, signals: RouteSignals) -> str:
    excerpts = signals.excerpts or [""] * len(signals.headings)
    headings = (
        "\n".join(
            f"- {h}: {e}" if e else f"- {h}"
            for h, e in zip(signals.headings, excerpts, strict=False)
        )
        or "- none"
    )
    uncovered = "\n".join(f"- {u}" for u in signals.uncovered) or "- none"
    return (
        f"Question: {question}\n\n"
        f"Passages found by a first search, best first (heading: opening text):\n{headings}\n\n"
        f"Provisions those passages cite that the search did not bring:\n{uncovered}"
    )


class _ChatRoute(BaseModel):
    route: Route
    reason: str


_CHAT_SYSTEM = (
    "You are the router of a question-answering system over a document collection. "
    "A first search has run; you see the question, the passages it found (heading and the "
    "opening of the text) and the provisions those passages cite that the search did not "
    "bring. The answer is written from the whole passages, so a detail missing from an "
    "opening may well come later in the passage. "
    'Choose "agent" only when something the question depends on has no passage among those '
    "found: an entity, person, work, event or provision it names or implies, or a cited "
    "provision listed as not brought. Do not guess what a passage contains beyond its heading "
    'and opening, and do not choose "agent" only because a specific detail (a date, a number, '
    'a name) is not in an opening. Otherwise choose "answer". '
    "Write `reason` as one sentence in {language}, naming what is missing or why it is enough. "
    'Reply with a JSON object: {{"route": "answer" | "agent", "reason": string}}.'
)


class ChatRouter:
    """Routes with a chat model's structured answer."""

    def __init__(self, chat: ChatModel):
        self.chat = chat

    def decide(self, question: str, signals: RouteSignals, language: Language) -> RouteInfo:
        messages = [
            {"role": "system", "content": _CHAT_SYSTEM.format(language=_LANGUAGE_NAMES[language])},
            {"role": "user", "content": _evidence(question, signals)},
        ]
        start = time.perf_counter()
        out, usage = self.chat.complete_json(messages, _ChatRoute)
        return RouteInfo(
            route=out.route,
            reason=out.reason,
            usage=usage,
            latency_ms=(time.perf_counter() - start) * 1000,
        )


_S1_QUESTIONS: dict[Language, dict] = {
    "it": {
        "route": {
            "type": "choice",
            "instructions": "I passaggi trovati bastano per rispondere, o serve cercare e leggere "
            "altre disposizioni?",
            "criteria": {
                "answer": "Rispondere ora con i passaggi trovati",
                "agent": "Cercare e leggere altre disposizioni",
            },
        },
        "coverage": {
            "type": "score",
            "instructions": "Quanto i passaggi trovati coprono tutto ciò che la domanda chiede?",
            "criteria": ["per niente", "in parte", "quasi tutto", "completamente"],
        },
        "linking": {
            "type": "noul",
            "instructions": "La domanda chiede di collegare più disposizioni o più fatti distinti?",
        },
    },
    "en": {
        "route": {
            "type": "choice",
            "instructions": "Are the passages found enough to answer, or must other provisions "
            "be searched and read?",
            "criteria": {
                "answer": "Answer now from the passages found",
                "agent": "Search and read other provisions",
            },
        },
        "coverage": {
            "type": "score",
            "instructions": "How much of what the question asks do the passages found cover?",
            "criteria": ["nothing", "some", "most", "all"],
        },
        "linking": {
            "type": "noul",
            "instructions": "Does the question ask to connect several provisions or distinct "
            "facts?",
        },
    },
}


class SystemOneRouter:
    """Routes with a System One classification endpoint (``<base_url>/systemone``)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        threshold: float,
        http_client: httpx.Client | None = None,
    ):
        self.url = base_url.rstrip("/") + "/systemone"
        self.model = model
        self.threshold = threshold
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = http_client or httpx.Client(timeout=60)

    def decide(self, question: str, signals: RouteSignals, language: Language) -> RouteInfo:
        body = {
            "model": self.model,
            "state": _evidence(question, signals),
            "questions": _S1_QUESTIONS[language],
        }
        start = time.perf_counter()
        try:
            response = self._client.post(self.url, json=body, headers=self._headers)
        except httpx.HTTPError as exc:
            raise InferenceError(f"router endpoint error: {type(exc).__name__}") from None
        latency_ms = (time.perf_counter() - start) * 1000
        if response.status_code >= 400:
            raise InferenceError(
                f"router endpoint error: {response.status_code} {_error_message(response)}"
            )
        try:
            data = response.json()
            answers = data["answers"]
            p_agent = float(answers["route"]["probabilities"]["agent"])
            coverage = float(answers["coverage"]["score"])
            linking = float(answers["linking"]["noul"])
            tokens = int(data.get("usage", {}).get("input_tokens", 0))
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMOutputError(
                f"System One response without the expected answers: {exc!r}"
            ) from None
        route: Route = "agent" if p_agent >= self.threshold else "answer"
        reason = f"route: {route} {p_agent:.2f} · coverage {coverage:.1f}/3 · linking {linking:.2f}"
        return RouteInfo(
            route=route,
            reason=reason,
            p_agent=p_agent,
            usage=Usage(prompt_tokens=tokens, completion_tokens=0, calls=1),
            latency_ms=latency_ms,
        )


def _error_message(response: httpx.Response) -> str:
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = response.text
    return json.dumps(str(message)[:200])
