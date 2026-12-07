import subprocess
import sys

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from glossator.errors import InferenceError, LLMOutputError
from glossator.inference.openai_compat import OpenAIChat, OpenAIEmbedder
from glossator.inference.rerank import RemoteReranker
from glossator.telemetry import genai_span, setup_tracing, tracing_enabled


class RawAnswer(BaseModel):
    answer: str


def client(status: int, payload: dict) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(status, json=payload))
    )


def chat_payload() -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"answer": "a"}'},
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }


def spans_named(exporter, name):
    return [s for s in exporter.get_finished_spans() if s.name == name]


def test_chat_span_has_genai_attributes(span_exporter):
    span_exporter.clear()
    chat = OpenAIChat("http://llm/v1", "", "m", http_client=client(200, chat_payload()))
    chat.complete_json([{"role": "user", "content": "q"}], RawAnswer)
    (span,) = spans_named(span_exporter, "chat m")
    assert span.attributes["gen_ai.operation.name"] == "chat"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "m"
    assert (
        span.attributes["gen_ai.usage.input_tokens"],
        span.attributes["gen_ai.usage.output_tokens"],
    ) == (11, 3)
    assert "answer" not in str(dict(span.attributes))  # no prompt or response content


def test_embedding_span_records_usage(span_exporter):
    span_exporter.clear()
    payload = {
        "object": "list",
        "model": "e",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.0, 1.0]}],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }
    OpenAIEmbedder("http://e/v1", "", "e", 2, 8, http_client=client(200, payload)).embed(["t"])
    (span,) = spans_named(span_exporter, "embeddings e")
    assert span.attributes["gen_ai.operation.name"] == "embeddings"
    assert span.attributes["gen_ai.usage.input_tokens"] == 5


def test_failed_call_marks_span_error(span_exporter):
    span_exporter.clear()
    chat = OpenAIChat(
        "http://llm/v1", "", "m", http_client=client(400, {"error": {"message": "x"}})
    )
    with pytest.raises(InferenceError):
        chat.complete_json([{"role": "user", "content": "q"}], RawAnswer)
    (span,) = spans_named(span_exporter, "chat m")
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "InferenceError"


def test_tool_span_is_internal(span_exporter):
    span_exporter.clear()
    with genai_span("execute_tool", "search", {"gen_ai.tool.name": "search"}):
        pass
    (span,) = spans_named(span_exporter, "execute_tool search")
    assert span.kind == trace.SpanKind.INTERNAL
    assert span.attributes["gen_ai.operation.name"] == "execute_tool"


def test_rerank_span_counts_documents(span_exporter):
    span_exporter.clear()
    payload = {
        "results": [{"index": 0, "relevance_score": 1.0}, {"index": 1, "relevance_score": 0}]
    }
    RemoteReranker("http://rr/v1", "", "rm", http_client=client(200, payload)).score(
        "q", ["a", "b"]
    )
    (span,) = spans_named(span_exporter, "rerank rm")
    assert span.attributes["glossator.rerank.documents"] == 2


def test_setup_tracing_is_idempotent(span_exporter):
    provider = trace.get_tracer_provider()
    assert tracing_enabled()
    assert setup_tracing(endpoint="http://otel:4318") is True
    assert trace.get_tracer_provider() is provider


def test_no_endpoint_no_tracing():
    # A fresh interpreter: the global provider of this process is already installed.
    code = "from glossator.telemetry import setup_tracing; print(setup_tracing())"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False"


def test_bad_model_output_does_not_leak_into_span_status(span_exporter):
    span_exporter.clear()
    payload = chat_payload()
    payload["choices"][0]["message"]["content"] = "SECRET-MODEL-OUTPUT"
    chat = OpenAIChat("http://llm/v1", "", "m", http_client=client(200, payload))
    with pytest.raises(LLMOutputError):
        chat.complete_json([{"role": "user", "content": "q"}], RawAnswer)
    span = spans_named(span_exporter, "chat m")[-1]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "LLMOutputError"
    assert "SECRET" not in (span.status.description or "")
    assert "SECRET" not in str(dict(span.attributes))


def test_complete_tools_records_usage(span_exporter):
    span_exporter.clear()
    payload = chat_payload()
    payload["choices"][0]["message"]["content"] = "hi"
    chat = OpenAIChat("http://llm/v1", "", "m", http_client=client(200, payload))
    chat.complete_tools([{"role": "user", "content": "q"}], [])
    (span,) = spans_named(span_exporter, "chat m")
    assert (
        span.attributes["gen_ai.usage.input_tokens"],
        span.attributes["gen_ai.usage.output_tokens"],
    ) == (11, 3)
