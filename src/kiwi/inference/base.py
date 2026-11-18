from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.calls + other.calls,
        )


class ChatModel(Protocol):
    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]: ...


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]: ...
