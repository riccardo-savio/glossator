"""Strategy contract, request model and registry."""

from typing import Literal, Protocol

import psycopg
from pydantic import BaseModel, Field, field_validator

from glossator.domain import Corpus, ScoredChunk
from glossator.errors import ConfigError
from glossator.inference.base import Embedder, Usage


class AskRequest(BaseModel):
    question: str
    corpus_id: str
    strategy: Literal["dense", "hybrid", "hybrid+rerank", "agentic", "long-context", "auto"] = (
        "hybrid"
    )
    profile: str = "plain"
    top_k: int = Field(default=8, ge=1)
    max_steps: int = Field(default=8, ge=1, le=30)
    max_tokens: int = Field(default=100_000, ge=1_000)
    answer_format: Literal["prose", "short"] = "prose"

    @field_validator("question")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be empty")
        return v


class RetrievalStrategy(Protocol):
    name: str

    def retrieve(
        self, conn: psycopg.Connection, req: AskRequest, corpus: Corpus, embedder: Embedder
    ) -> tuple[list[ScoredChunk], Usage]: ...


def get_strategy(name: str) -> RetrievalStrategy:
    """Return the strategy registered under ``name``; ``ConfigError`` if unknown."""
    from glossator.strategies.simple import DenseStrategy, HybridRerankStrategy, HybridStrategy

    registry: dict[str, RetrievalStrategy] = {
        s.name: s for s in (DenseStrategy(), HybridStrategy(), HybridRerankStrategy())
    }
    registry["auto"] = HybridStrategy()  # auto routes after a hybrid search
    try:
        return registry[name]
    except KeyError:
        raise ConfigError(
            f"unknown strategy {name!r}; valid strategies: {', '.join(sorted(registry))}"
        ) from None
