"""OpenTelemetry tracing with the GenAI semantic conventions.

Tracing is opt-in: ``setup_tracing`` installs a global ``TracerProvider`` only when an
exporter or an OTLP endpoint is given. DBOS reuses that provider for its workflow and step
spans, so the spans created here nest under them. Spans never carry prompt or answer text.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from glossator.inference.base import Usage

_enabled = False


def setup_tracing(
    service_name: str = "glossator",
    endpoint: str | None = None,
    exporter: SpanExporter | None = None,
) -> bool:
    """Install the global tracer provider; idempotent. Returns whether tracing is enabled.

    Once installed, later calls (even with different arguments) are ignored.
    """
    global _enabled
    if _enabled:
        return True
    if exporter is not None:
        processor = SimpleSpanProcessor(exporter)
    elif endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        processor = BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")
        )
    else:
        return False
    provider = TracerProvider(resource=Resource({"service.name": service_name}))
    provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)
    _enabled = True
    return True


def tracing_enabled() -> bool:
    return _enabled


@contextmanager
def _span(name: str, kind: SpanKind, attributes: dict) -> Iterator[Span]:
    with trace.get_tracer("glossator").start_as_current_span(
        name,
        kind=kind,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR))
            raise


@contextmanager
def genai_span(
    operation: Literal["chat", "embeddings", "execute_tool"], name: str, attributes: dict
) -> Iterator[Span]:
    """A GenAI span ``"{operation} {name}"``; an exception marks it ERROR and propagates."""
    kind = SpanKind.INTERNAL if operation == "execute_tool" else SpanKind.CLIENT
    with _span(
        f"{operation} {name}", kind, {"gen_ai.operation.name": operation, **attributes}
    ) as span:
        yield span


def record_usage(span: Span, usage: Usage) -> None:
    span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
    span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)


@contextmanager
def rerank_span(model: str, documents: int) -> Iterator[Span]:
    """A span ``"rerank {model}"`` (no GenAI convention covers reranking)."""
    with _span(
        f"rerank {model}", SpanKind.CLIENT, {"glossator.rerank.documents": documents}
    ) as span:
        yield span
