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


class ToolSpec(BaseModel):
    """A tool the model may call; ``parameters`` is a JSON Schema."""

    name: str
    description: str
    parameters: dict


class ToolCall(BaseModel):
    """A tool call requested by the model; ``arguments`` is the model's raw JSON text."""

    id: str
    name: str
    arguments: str


class AssistantTurn(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = []

    def to_message(self) -> dict:
        """This turn as an OpenAI-format assistant message."""
        message: dict = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in self.tool_calls
            ]
        return message


def tool_message(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class ChatModel(Protocol):
    def complete_json(self, messages: list[dict], schema: type[T]) -> tuple[T, Usage]: ...

    def complete_tools(
        self, messages: list[dict], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, Usage]: ...


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]: ...
