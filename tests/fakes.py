"""Deterministic inference fakes: no network, no credentials."""

import hashlib
import json
import math
import os
import re

from kiwi.inference.base import T, Usage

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


class ScriptedChat:
    """Returns scripted responses in order and records the messages it receives."""

    def __init__(self, responses: list[dict | str] | None = None):
        self.responses: list[dict | str] = list(responses or [])
        self.received: list[list[dict]] = []
        self.calls = 0

    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
        self.received.append(messages)
        if self.calls >= len(self.responses):
            raise AssertionError("ScriptedChat ran out of responses")
        response = self.responses[self.calls]
        self.calls += 1
        if isinstance(response, str):
            response = json.loads(response)
        return schema.model_validate(response), Usage(prompt_tokens=1, completion_tokens=1, calls=1)


class CitingChat:
    """Answers with a fixed text citing the first [uuid] found in the prompt."""

    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
        text = "\n".join(str(m.get("content", "")) for m in messages)
        match = _UUID_IN_BRACKETS.search(text)
        citations = [match.group(1)] if match else []
        result = schema.model_validate({"answer": "fake answer", "citations": citations})
        return result, Usage(prompt_tokens=len(text.split()), completion_tokens=2, calls=1)


class CrashingEmbedder(HashEmbedder):
    """HashEmbedder that kills the process on ``embed`` while the crash flag file exists.

    The flag file (path in ``KIWI_TEST_CRASH_FLAG``) is deleted before exiting, so only
    the first ``embed`` call crashes: a restarted process embeds normally.
    """

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        flag = os.environ.get("KIWI_TEST_CRASH_FLAG")
        if flag and os.path.exists(flag):
            os.remove(flag)
            os._exit(1)
        return super().embed(texts)


def fake_env(database_url: str) -> dict[str, str]:
    """Environment that points kiwi at ``database_url`` and wires in the fakes (no network)."""
    return {
        "DATABASE_URL": database_url,
        "EMBED_DIM": "8",
        "LLM_BASE_URL": "http://llm.invalid/v1",
        "LLM_MODEL": "fake-chat",
        "EMBED_BASE_URL": "http://embed.invalid/v1",
        "EMBED_MODEL": "fake-embed",
        "KIWI_CHAT_FACTORY": "tests.fakes:fake_chat_factory",
        "KIWI_EMBEDDER_FACTORY": "tests.fakes:fake_embedder_factory",
    }


def fake_embedder_factory(settings) -> HashEmbedder:
    return HashEmbedder(settings.embed_dim)


# Chat model a test installs for its duration (see the ``scripted_chat`` fixture).
_chat_override: ScriptedChat | None = None


def set_chat_override(chat: ScriptedChat | None) -> None:
    global _chat_override
    _chat_override = chat


def fake_chat_factory(settings) -> CitingChat | ScriptedChat:
    return _chat_override if _chat_override is not None else CitingChat()


def crashing_embedder_factory(settings) -> CrashingEmbedder:
    return CrashingEmbedder(settings.embed_dim)


def unauthorized_embedder_factory(settings):
    """A real OpenAIEmbedder whose endpoint answers 401 (exercises the error translation)."""
    import httpx

    from kiwi.inference.openai_compat import OpenAIEmbedder

    def deny(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})

    client = httpx.Client(transport=httpx.MockTransport(deny))
    return OpenAIEmbedder(
        settings.embed_base_url, "", settings.embed_model, settings.embed_dim, 8, http_client=client
    )
