import threading
from typing import TYPE_CHECKING, Protocol

import httpx

from glossator.domain import ScoredChunk
from glossator.errors import ConfigError, InferenceError
from glossator.telemetry import rerank_span

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

_TIMEOUT_S = 30.0


class Reranker(Protocol):
    model: str

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text, in the order of ``texts``."""
        ...


def _encoder_class() -> "type[TextCrossEncoder]":
    # Imported on first use: fastembed loads onnxruntime, which is slow to import and logs
    # hardware warnings on some hosts, and only the local reranker needs it.
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder


def _supported_models() -> list[str]:
    # Metadata only: nothing is downloaded.
    return [m["model"] for m in _encoder_class().list_supported_models()]


class LocalReranker:
    """Cross-encoder run in-process with fastembed (ONNX); the model loads on first use."""

    def __init__(self, model: str):
        supported = _supported_models()
        if model not in supported:
            multilingual = [m for m in supported if "multilingual" in m or "m3" in m]
            raise ConfigError(
                f"Unsupported local rerank model {model!r}; supported multilingual models: "
                f"{', '.join(multilingual)} (all supported: {', '.join(supported)})"
            )
        self.model = model
        self._encoder = None
        self._load_lock = threading.Lock()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with rerank_span(self.model, len(texts)):
            return self._score(query, texts)

    def _score(self, query: str, texts: list[str]) -> list[float]:
        with self._load_lock:
            if self._encoder is None:
                try:
                    self._encoder = _encoder_class()(model_name=self.model)
                except Exception as exc:
                    raise InferenceError(
                        f"could not load rerank model {self.model!r}: {exc}; "
                        "set RERANK_MODEL or RERANK_PROVIDER=remote"
                    ) from None
        try:
            return [float(s) for s in self._encoder.rerank(query, texts)]
        except Exception as exc:
            raise InferenceError(f"rerank model {self.model!r} failed: {exc}") from None


class RemoteReranker:
    """Reranker behind an OpenAI-style ``/rerank`` endpoint (Jina, Cohere, TEI, vLLM...)."""

    def __init__(
        self, base_url: str, api_key: str, model: str, http_client: httpx.Client | None = None
    ):
        self._url = f"{base_url.rstrip('/')}/rerank"
        self._api_key = api_key
        self.model = model
        self._http = http_client

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with rerank_span(self.model, len(texts)):
            return self._score(query, texts)

    def _score(self, query: str, texts: list[str]) -> list[float]:
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        body = {"model": self.model, "query": query, "documents": texts, "top_n": len(texts)}
        try:
            client = self._http or httpx.Client(timeout=_TIMEOUT_S)
            try:
                response = client.post(self._url, json=body, headers=headers, timeout=_TIMEOUT_S)
            finally:
                if self._http is None:
                    client.close()
        except httpx.HTTPError as exc:
            raise InferenceError(f"rerank endpoint error: {exc}") from None
        if response.status_code != 200:
            raise InferenceError(
                f"rerank endpoint error: {response.status_code} {response.text[:200]}"
            )
        try:
            results = response.json()["results"]
            scores: dict[int, float] = {}
            for item in results:
                index = int(item["index"])
                if index in scores:
                    raise ValueError(f"duplicate index {index}")
                scores[index] = float(item["relevance_score"])
        except (ValueError, KeyError, TypeError) as exc:
            raise InferenceError(f"rerank endpoint error: malformed response: {exc}") from None
        if set(scores) != set(range(len(texts))):
            raise InferenceError(
                f"rerank endpoint error: expected indices 0..{len(texts) - 1}, got {sorted(scores)}"
            )
        return [scores[i] for i in range(len(texts))]


def rerank_chunks(
    reranker: Reranker, query: str, chunks: list[ScoredChunk], k: int
) -> list[ScoredChunk]:
    """The ``k`` best chunks by reranker score (ties keep input order)."""
    if not chunks:
        return []
    scores = reranker.score(query, [c.chunk.index_text() for c in chunks])
    ranked = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:k]
    return [ScoredChunk(chunk=chunks[i].chunk, score=scores[i]) for i in ranked]
