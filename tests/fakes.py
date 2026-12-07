"""Deterministic inference fakes: no network, no credentials."""

import hashlib
import json
import math
import os
import re
import threading

from glossator.errors import LLMOutputError
from glossator.inference.base import AssistantTurn, T, ToolCall, ToolSpec, Usage

# Markers that make CitingChat.complete_json fail (see CitingChat).
FAIL_ME = "FAIL_ME"
UNJUDGEABLE = "UNJUDGEABLE"

_TOKEN = re.compile(r"\w+")
_UUID_IN_BRACKETS = re.compile(
    r"\[\s*([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\s*\]"
)


class HashEmbedder:
    """Bag-of-words embedder: each token adds weight to a hash-selected dimension."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def _vector(self, text: str) -> tuple[list[float], int]:
        tokens = _TOKEN.findall(text.lower())
        vec = [0.0] * self.dim
        for token in tokens:
            h = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big")
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec, len(tokens)
        return [x / norm for x in vec], len(tokens)

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        vectors = []
        tokens = 0
        for text in texts:
            vec, n = self._vector(text)
            vectors.append(vec)
            tokens += n
        return vectors, Usage(prompt_tokens=tokens, calls=1)


class OverlapReranker:
    """Scores a text by the number of tokens it shares with the query."""

    model = "fake-rerank"

    def score(self, query: str, texts: list[str]) -> list[float]:
        wanted = set(_TOKEN.findall(query.lower()))
        return [float(len(wanted & set(_TOKEN.findall(t.lower())))) for t in texts]


def _usage_of(response: dict) -> Usage:
    u = response.get("usage")
    if u is None:
        return Usage(prompt_tokens=1, completion_tokens=1, calls=1)
    return Usage(u["prompt_tokens"], u["completion_tokens"], 1)


def calls(*pairs):
    """A scripted ``complete_tools`` response that calls each ``(name, arguments)`` pair."""
    return {
        "content": None,
        "tool_calls": [{"name": n, "arguments": a} for n, a in pairs],
    }


def _call_json(arguments: dict | str) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments)


class ScriptedChat:
    """Returns scripted responses in order and records what it receives.

    ``complete_json`` responses are schema dicts (or JSON strings); ``complete_tools``
    responses are ``{"content", "tool_calls": [{"name", "arguments", "id"?}], "usage"?}``.
    Both consume the same ``responses`` list; either may carry an optional ``usage``.
    """

    def __init__(self, responses: list[dict | str] | None = None):
        self.responses: list[dict | str] = list(responses or [])
        self.received: list[list[dict]] = []
        self.received_tools: list[list[ToolSpec]] = []
        self.calls = 0
        # When set, every model call waits for it (timeout 10 s) before answering.
        self.gate: threading.Event | None = None

    def _next(self, messages: list[dict]) -> dict:
        if self.gate is not None and not self.gate.wait(timeout=10):
            raise AssertionError("ScriptedChat gate was never released")
        # Shallow copy: an agent loop appends to the same list after each call.
        self.received.append(list(messages))
        if self.calls >= len(self.responses):
            raise AssertionError("ScriptedChat ran out of responses")
        response = self.responses[self.calls]
        self.calls += 1
        return json.loads(response) if isinstance(response, str) else dict(response)

    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
        response = self._next(messages)
        usage = _usage_of(response)
        response.pop("usage", None)
        return schema.model_validate(response), usage

    def complete_tools(
        self, messages: list[dict], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, Usage]:
        self.received_tools.append(list(tools))
        n = self.calls
        response = self._next(messages)
        calls = [
            ToolCall(
                id=c.get("id") or f"call_{n}_{i}",
                name=c["name"],
                arguments=_call_json(c["arguments"]),
            )
            for i, c in enumerate(response.get("tool_calls", []))
        ]
        turn = AssistantTurn(content=response.get("content"), tool_calls=calls)
        return turn, _usage_of(response)


class CitingChat:
    """Answers with a fixed text citing the first [uuid] found in the prompt.

    ``complete_json`` fails with ``LLMOutputError`` when a user message contains ``FAIL_ME``:
    a failure tied to the question, so it is deterministic even when runs go in parallel.
    The judge's call alone fails the same way when the question contains ``UNJUDGEABLE``.
    """

    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
        if any(m.get("role") == "user" and FAIL_ME in str(m.get("content", "")) for m in messages):
            raise LLMOutputError("fake failure")
        text = "\n".join(str(m.get("content", "")) for m in messages)
        if schema.__name__ == "ChunkContext":
            result = schema.model_validate({"context": "fake context"})
            return result, Usage(prompt_tokens=len(text.split()), completion_tokens=2, calls=1)
        if schema.__name__ == "DraftQuestion":
            result = schema.model_validate(
                {"question": "fake question?", "reference_answer": "fake reference"}
            )
            return result, Usage(prompt_tokens=len(text.split()), completion_tokens=2, calls=1)
        if schema.__name__ == "JudgeVerdict":
            if UNJUDGEABLE in text:
                raise LLMOutputError("fake judge failure")
            result = schema.model_validate({"correct": True, "faithful": True, "rationale": "fake"})
            return result, Usage(prompt_tokens=len(text.split()), completion_tokens=2, calls=1)
        match = _UUID_IN_BRACKETS.search(text)
        citations = [match.group(1)] if match else []
        result = schema.model_validate({"answer": "fake answer", "citations": citations})
        return result, Usage(prompt_tokens=len(text.split()), completion_tokens=2, calls=1)

    def complete_tools(
        self, messages: list[dict], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, Usage]:
        """Search once with the question, then answer citing the first [uuid] of the result."""
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if not tool_messages:
            first_user = next(
                (str(m.get("content", "")) for m in messages if m["role"] == "user"), ""
            )
            question = first_user.partition("Question: ")[2].split("\n", 1)[0]
            name, arguments = "search", {"query": question, "mode": "hybrid"}
        else:
            match = _UUID_IN_BRACKETS.search(str(tool_messages[-1].get("content", "")))
            name = "answer"
            arguments = {"text": "fake answer", "citations": [match.group(1)] if match else []}
        call = ToolCall(id="call_citing", name=name, arguments=json.dumps(arguments))
        return AssistantTurn(tool_calls=[call]), Usage(
            prompt_tokens=1, completion_tokens=1, calls=1
        )


class CrashingChat(CitingChat):
    """CitingChat that logs each ``complete_tools`` call and can kill the process.

    Every call appends a line to the file in ``GLOSSATOR_TEST_CHAT_LOG``. Once the log holds
    ``GLOSSATOR_TEST_CRASH_AT`` lines (default 2) and the flag file (``GLOSSATOR_TEST_CRASH_FLAG``)
    exists, the flag is deleted and the process exits, so only the first process crashes:
    a restarted one runs normally.
    """

    def complete_tools(
        self, messages: list[dict], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, Usage]:
        log = os.environ.get("GLOSSATOR_TEST_CHAT_LOG")
        if log:
            with open(log, "a") as f:
                f.write("complete_tools\n")
            with open(log) as f:
                calls = len(f.read().splitlines())
            flag = os.environ.get("GLOSSATOR_TEST_CRASH_FLAG")
            crash_at = int(os.environ.get("GLOSSATOR_TEST_CRASH_AT", "2"))
            if calls >= crash_at and flag and os.path.exists(flag):
                os.remove(flag)
                os._exit(1)
        return super().complete_tools(messages, tools)


class CrashingContextChat(CitingChat):
    """CitingChat that logs each ``complete_json`` call and dies on the third while flagged.

    Every call appends a line to ``GLOSSATOR_TEST_CHAT_LOG``; on the third, if the flag file
    (``GLOSSATOR_TEST_CRASH_FLAG``) exists, it is deleted and the process exits.
    """

    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
        log = os.environ.get("GLOSSATOR_TEST_CHAT_LOG")
        if log:
            with open(log, "a") as f:
                f.write("complete_json\n")
            with open(log) as f:
                calls = len(f.read().splitlines())
            flag = os.environ.get("GLOSSATOR_TEST_CRASH_FLAG")
            if calls == 3 and flag and os.path.exists(flag):
                os.remove(flag)
                os._exit(1)
        return super().complete_json(messages, schema)


class CrashingEmbedder(HashEmbedder):
    """HashEmbedder that kills the process on ``embed`` while the crash flag file exists.

    The flag file (path in ``GLOSSATOR_TEST_CRASH_FLAG``) is deleted before exiting, so only
    the first ``embed`` call crashes: a restarted process embeds normally.
    """

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        flag = os.environ.get("GLOSSATOR_TEST_CRASH_FLAG")
        if flag and os.path.exists(flag):
            os.remove(flag)
            os._exit(1)
        return super().embed(texts)


def fake_env(database_url: str) -> dict[str, str]:
    """Environment that points glossator at ``database_url`` and wires in the fakes (no network)."""
    return {
        "DATABASE_URL": database_url,
        "EMBED_DIM": "8",
        "LLM_BASE_URL": "http://llm.invalid/v1",
        "LLM_MODEL": "fake-chat",
        "EMBED_BASE_URL": "http://embed.invalid/v1",
        "EMBED_MODEL": "fake-embed",
        "GLOSSATOR_CHAT_FACTORY": "tests.fakes:fake_chat_factory",
        "GLOSSATOR_EMBEDDER_FACTORY": "tests.fakes:fake_embedder_factory",
        "GLOSSATOR_RERANKER_FACTORY": "tests.fakes:fake_reranker_factory",
        "GLOSSATOR_ROUTER_FACTORY": "tests.fakes:fake_router_factory",
    }


def fake_embedder_factory(settings) -> HashEmbedder:
    return HashEmbedder(settings.embed_dim)


def fake_reranker_factory(settings) -> OverlapReranker:
    return OverlapReranker()


# Chat model a test installs for its duration (see the ``scripted_chat`` fixture).
_chat_override: ScriptedChat | None = None


def set_chat_override(chat: ScriptedChat | None) -> None:
    global _chat_override
    _chat_override = chat


def fake_chat_factory(settings) -> CitingChat | ScriptedChat:
    return _chat_override if _chat_override is not None else CitingChat()


def crashing_embedder_factory(settings) -> CrashingEmbedder:
    return CrashingEmbedder(settings.embed_dim)


def crashing_chat_factory(settings) -> CrashingChat:
    return CrashingChat()


def crashing_context_chat_factory(settings) -> CrashingContextChat:
    return CrashingContextChat()


def unauthorized_embedder_factory(settings):
    """A real OpenAIEmbedder whose endpoint answers 401 (exercises the error translation)."""
    import httpx

    from glossator.inference.openai_compat import OpenAIEmbedder

    def deny(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})

    client = httpx.Client(transport=httpx.MockTransport(deny))
    return OpenAIEmbedder(
        settings.embed_base_url, "", settings.embed_model, settings.embed_dim, 8, http_client=client
    )


class ScriptedRouter:
    """Returns scripted routing decisions in order and records the questions it receives.

    A decision whose ``reason`` is ``"RAISE_INFERENCE"`` or ``"RAISE_OUTPUT"`` raises
    ``InferenceError`` or ``LLMOutputError`` instead. Every call appends a line to the file in
    ``GLOSSATOR_TEST_ROUTER_LOG``, if set.
    """

    def __init__(self, decisions: list | None = None):
        self.decisions = list(decisions or [])
        self.received: list[tuple] = []

    def decide(self, question, signals, language):
        from glossator.errors import InferenceError
        from glossator.routing import RouteInfo

        log = os.environ.get("GLOSSATOR_TEST_ROUTER_LOG")
        if log:
            with open(log, "a") as f:
                f.write("decide\n")
        self.received.append((question, signals, language))
        if len(self.received) > len(self.decisions):
            raise AssertionError("ScriptedRouter ran out of decisions")
        d = self.decisions[len(self.received) - 1]
        info = d if isinstance(d, RouteInfo) else RouteInfo.model_validate(d)
        if info.reason == "RAISE_INFERENCE":
            raise InferenceError("router endpoint error: 401 fake")
        if info.reason == "RAISE_OUTPUT":
            raise LLMOutputError("fake unusable router output")
        return info


def scripted_router_factory(settings):
    """A ScriptedRouter whose decisions come from ``GLOSSATOR_TEST_ROUTES`` (a JSON list).

    Without it, every decision is ``answer`` (enough for tests that do not route).
    """
    raw = os.environ.get("GLOSSATOR_TEST_ROUTES")
    decisions = json.loads(raw) if raw else [{"route": "answer", "reason": "fake"}] * 1000
    return ScriptedRouter(decisions)


# Router a test installs for its duration (see the ``scripted_router`` fixture).
_router_override: ScriptedRouter | None = None


def set_router_override(router: ScriptedRouter | None) -> None:
    global _router_override
    _router_override = router


def fake_router_factory(settings) -> ScriptedRouter:
    return _router_override if _router_override is not None else scripted_router_factory(settings)
