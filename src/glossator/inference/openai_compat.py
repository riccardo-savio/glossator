from typing import Literal

import httpx
import openai
from pydantic import ValidationError

from glossator.errors import ConfigError, InferenceError, LLMOutputError
from glossator.inference.base import AssistantTurn, T, ToolCall, ToolSpec, Usage
from glossator.telemetry import genai_span, record_usage

_SNIPPET_CHARS = 200


DEFAULT_TIMEOUT_S = 180.0
CONNECT_TIMEOUT_S = 10.0


def _client(
    base_url: str,
    api_key: str,
    http_client: httpx.Client | None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = 2,
) -> openai.OpenAI:
    # The SDK requires a non-empty key; local servers usually ignore it. Its default timeout
    # (600 s per attempt) would hold a run for half an hour on a connection that went dead.
    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key or "not-needed",
        max_retries=max_retries,
        timeout=httpx.Timeout(timeout_s, connect=CONNECT_TIMEOUT_S),
        http_client=http_client,
    )


def _model_span(operation: Literal["chat", "embeddings"], model: str):
    return genai_span(
        operation, model, {"gen_ai.provider.name": "openai", "gen_ai.request.model": model}
    )


def _endpoint_error(kind: str, exc: openai.APIError) -> InferenceError:
    """A picklable summary of an SDK error (SDK exceptions cannot be unpickled by DBOS)."""
    status = getattr(exc, "status_code", None)
    message = str(getattr(exc, "message", "") or exc)
    return InferenceError(f"{kind} endpoint error: {f'{status} ' if status else ''}{message}")


class OpenAIChat:
    """Chat model behind an OpenAI-compatible endpoint, returning schema-validated JSON."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        http_client: httpx.Client | None = None,
        extra_body: dict | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 2,
    ):
        self._client = _client(base_url, api_key, http_client, timeout_s, max_retries)
        self._model = model
        self._extra_body = extra_body  # server-specific options, sent as they are

    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
        with _model_span("chat", self._model) as span:
            result, usage = self._complete_json(messages, schema)
            record_usage(span, usage)
            return result, usage

    def _complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
                "strict": False,
            },
        }
        usage = Usage()
        content = ""
        error: Exception | None = None
        for _ in range(2):
            try:
                response = self._client.chat.completions.create(
                    extra_body=self._extra_body,
                    model=self._model,
                    messages=messages,
                    response_format=response_format,
                )
            except openai.APIError as exc:
                raise _endpoint_error("chat", exc) from None
            u = response.usage
            usage += Usage(
                prompt_tokens=u.prompt_tokens if u else 0,
                completion_tokens=u.completion_tokens if u else 0,
                calls=1,
            )
            content = (response.choices[0].message.content or "") if response.choices else ""
            try:
                return schema.model_validate_json(content), usage
            except ValidationError as exc:
                error = exc
        raise LLMOutputError(
            f"Model output is not valid {schema.__name__} JSON after retry: "
            f"{content[:_SNIPPET_CHARS]!r}",
            usage=usage,
        ) from error

    def complete_tools(
        self, messages: list[dict], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, Usage]:
        """One tool-calling turn. No retry: the agent validates what comes back."""
        with _model_span("chat", self._model) as span:
            turn, usage = self._complete_tools(messages, tools)
            record_usage(span, usage)
            return turn, usage

    def _complete_tools(
        self, messages: list[dict], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, Usage]:
        try:
            response = self._client.chat.completions.create(
                extra_body=self._extra_body,
                model=self._model,
                messages=messages,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        },
                    }
                    for t in tools
                ],
                tool_choice="auto",
            )
        except openai.BadRequestError as exc:
            if any(m.get("role") == "tool" for m in messages):
                # Not the first tool-enabled call: the endpoint handled tools before, so
                # this is something else (e.g. context overflow), not a missing capability.
                raise _endpoint_error("chat", exc) from None
            message = str(getattr(exc, "message", "") or exc)
            raise ConfigError(
                f"Chat model {self._model!r} rejected the request: {message}; "
                "the agentic strategy needs a chat model with tool calling"
            ) from None
        except openai.APIError as exc:
            raise _endpoint_error("chat", exc) from None
        u = response.usage
        usage = Usage(
            prompt_tokens=u.prompt_tokens if u else 0,
            completion_tokens=u.completion_tokens if u else 0,
            calls=1,
        )
        message = response.choices[0].message if response.choices else None
        calls = [
            ToolCall(
                id=c.id or f"call_{i}",
                name=c.function.name,
                arguments=c.function.arguments or "{}",
            )
            for i, c in enumerate(message.tool_calls or [] if message else [])
            if c.type == "function"
        ]
        return AssistantTurn(content=message.content if message else None, tool_calls=calls), usage


class OpenAIEmbedder:
    """Embedding model behind an OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dim: int,
        batch_size: int,
        http_client: httpx.Client | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        self._client = _client(base_url, api_key, http_client, timeout_s)
        self._model = model
        self.dim = dim
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        with _model_span("embeddings", self._model) as span:
            vectors, usage = self._embed(texts)
            record_usage(span, usage)
            return vectors, usage

    def _embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        vectors: list[list[float]] = []
        usage = Usage()
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            try:
                response = self._client.embeddings.create(model=self._model, input=batch)
            except openai.APIError as exc:
                raise _endpoint_error("embedding", exc) from None
            if len(response.data) != len(batch):
                raise InferenceError(
                    f"embedding endpoint returned {len(response.data)} vectors "
                    f"for {len(batch)} inputs"
                )
            for item in sorted(response.data, key=lambda d: d.index):
                if len(item.embedding) != self.dim:
                    raise ConfigError(
                        f"Embedding dimension mismatch: expected {self.dim}, "
                        f"got {len(item.embedding)} (check EMBED_DIM / EMBED_MODEL)"
                    )
                vectors.append(item.embedding)
            u = response.usage
            usage += Usage(prompt_tokens=u.prompt_tokens if u else 0, calls=1)
        return vectors, usage
