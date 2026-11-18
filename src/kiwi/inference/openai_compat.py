import httpx
import openai
from pydantic import ValidationError

from kiwi.errors import ConfigError, LLMOutputError
from kiwi.inference.base import T, Usage

_SNIPPET_CHARS = 200


def _client(base_url: str, api_key: str, http_client: httpx.Client | None) -> openai.OpenAI:
    # The SDK requires a non-empty key; local servers usually ignore it.
    return openai.OpenAI(
        base_url=base_url,
        api_key=api_key or "not-needed",
        max_retries=2,
        http_client=http_client,
    )


class OpenAIChat:
    """Chat model behind an OpenAI-compatible endpoint, returning schema-validated JSON."""

    def __init__(
        self, base_url: str, api_key: str, model: str, http_client: httpx.Client | None = None
    ):
        self._client = _client(base_url, api_key, http_client)
        self._model = model

    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]:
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
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                response_format=response_format,
            )
            u = response.usage
            usage += Usage(
                prompt_tokens=u.prompt_tokens if u else 0,
                completion_tokens=u.completion_tokens if u else 0,
                calls=1,
            )
            content = response.choices[0].message.content or ""
            try:
                return schema.model_validate_json(content), usage
            except ValidationError as exc:
                error = exc
        raise LLMOutputError(
            f"Model output is not valid {schema.__name__} JSON after retry: "
            f"{content[:_SNIPPET_CHARS]!r}"
        ) from error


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
    ):
        self._client = _client(base_url, api_key, http_client)
        self._model = model
        self.dim = dim
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        vectors: list[list[float]] = []
        usage = Usage()
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(model=self._model, input=batch)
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
