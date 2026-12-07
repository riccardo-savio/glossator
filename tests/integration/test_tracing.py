import pytest
from tests.fakes import calls

from glossator.strategies.base import AskRequest
from glossator.workflows.ask import ask_wf

pytestmark = pytest.mark.integration


def test_tool_span_is_child_of_dbos_step(dbos_runtime, indexed_gdpr, scripted_chat, span_exporter):
    scripted_chat.responses = [
        calls(("search", {"query": "consenso"})),
        {
            "content": None,
            "tool_calls": [{"name": "answer", "arguments": {"text": "ok", "citations": []}}],
        },
    ]
    span_exporter.clear()
    result = ask_wf(AskRequest(question="consenso", corpus_id="gdpr", strategy="agentic"))
    spans = {s.context.span_id: s for s in span_exporter.get_finished_spans()}
    tool = next(s for s in spans.values() if s.name == "execute_tool search")
    parent = spans[tool.parent.span_id]
    assert parent.name == "tool_step"
    assert parent.attributes["dbos.operation.workflow_id"] == result.run_id
