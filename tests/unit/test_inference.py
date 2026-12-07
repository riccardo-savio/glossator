import json
import pickle

import httpx
import pytest
from pydantic import BaseModel
from tests.fakes import CitingChat, HashEmbedder, ScriptedChat

from glossator.config import Settings
from glossator.errors import (
    ConfigError,
    InferenceError,
    LLMOutputError,
    NotFoundError,
    SourceError,
)
from glossator.inference.base import AssistantTurn, ToolCall, ToolSpec, Usage, tool_message
from glossator.inference.factory import _load, get_chat_model, get_embedder
from glossator.inference.openai_compat import OpenAIChat, OpenAIEmbedder


class Answer(BaseModel):
    answer: str
    citations: list[str]


class Mock:
    """Records requests and serves canned JSON through an httpx.MockTransport."""

    def __init__(self, handler):
        self.requests: list[dict] = []
        self._handler = handler
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        status, payload = 200, self._handler(body, len(self.requests))
        if isinstance(payload, tuple):
            status, payload = payload
        return httpx.Response(status, json=payload)


def embedding_handler(dim, shuffle=False):
    def handler(body, _n):
        inputs = body["input"]
        data = [
            {"object": "embedding", "index": i, "embedding": [float(len(t))] * dim}
            for i, t in enumerate(inputs)
        ]
        if shuffle:
            data.reverse()
        return {
            "object": "list",
            "model": "m",
            "data": data,
            "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)},
        }

    return handler


def chat_handler(*contents, usage=True):
    def handler(_body, n):
        out = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": contents[n - 1]},
                }
            ],
        }
        if usage:
            out["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return out

    return handler


def embedder(mock, dim=4, batch_size=2):
    return OpenAIEmbedder("http://x/v1", "", "m", dim, batch_size, http_client=mock.client)


def chat(mock):
    return OpenAIChat("http://x/v1", "", "m", http_client=mock.client)


MSGS = [{"role": "user", "content": "x"}]


def test_usage_add():
    assert Usage(1, 2, 3) + Usage(10, 20, 30) == Usage(11, 22, 33)


def test_embedder_batches_and_keeps_order():
    mock = Mock(embedding_handler(4, shuffle=True))
    vecs, usage = embedder(mock).embed(["a", "bb", "ccc"])
    assert len(mock.requests) == 2
    assert [v[0] for v in vecs] == [1.0, 2.0, 3.0]
    assert usage == Usage(prompt_tokens=3, calls=2)


def test_embedder_empty_input_makes_no_call():
    mock = Mock(embedding_handler(4))
    assert embedder(mock).embed([]) == ([], Usage())
    assert mock.requests == []


def test_embedder_wrong_dim_raises():
    mock = Mock(embedding_handler(3))
    with pytest.raises(ConfigError, match="4.*3|3.*4"):
        embedder(mock, dim=4, batch_size=8).embed(["a"])


def test_chat_returns_parsed_output_and_usage():
    mock = Mock(chat_handler('{"answer": "hi", "citations": ["c1"]}'))
    result, usage = chat(mock).complete_json(MSGS, Answer)
    assert result == Answer(answer="hi", citations=["c1"])
    assert usage == Usage(10, 5, 1)
    fmt = mock.requests[0]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["name"] == "Answer"
    assert fmt["json_schema"]["schema"]["properties"]["answer"]["type"] == "string"


def test_chat_retries_once_then_succeeds():
    mock = Mock(chat_handler("not json", '{"answer": "ok", "citations": []}'))
    result, usage = chat(mock).complete_json(MSGS, Answer)
    assert result.answer == "ok"
    assert usage == Usage(20, 10, 2)


def test_chat_retries_once_then_fails():
    mock = Mock(chat_handler("not json", "still not json"))
    with pytest.raises(LLMOutputError, match="still not json"):
        chat(mock).complete_json(MSGS, Answer)
    assert len(mock.requests) == 2


def test_chat_missing_usage_is_zero():
    mock = Mock(chat_handler('{"answer": "a", "citations": []}', usage=False))
    _, usage = chat(mock).complete_json(MSGS, Answer)
    assert usage == Usage(0, 0, 1)


def settings_with(**overrides) -> Settings:
    base = dict(
        database_url="postgresql://x",
        llm_base_url="http://l/v1",
        llm_model="m",
        embed_base_url="http://e/v1",
        embed_model="e",
        embed_dim=8,
    )
    return Settings(_env_file=None, **base, **overrides)


def test_factory_override():
    s = settings_with(
        GLOSSATOR_EMBEDDER_FACTORY="tests.fakes:fake_embedder_factory",
        GLOSSATOR_CHAT_FACTORY="tests.fakes:fake_chat_factory",
    )
    emb = get_embedder(s)
    assert isinstance(emb, HashEmbedder) and emb.dim == 8
    assert isinstance(get_chat_model(s), CitingChat)


def test_factory_default_builds_openai_adapters():
    s = settings_with()
    assert isinstance(get_chat_model(s), OpenAIChat)
    emb = get_embedder(s)
    assert isinstance(emb, OpenAIEmbedder) and emb.dim == 8


@pytest.mark.parametrize("path", ["nocolon", "tests.fakes:missing", "no.such.module:f", ":f"])
def test_factory_bad_path_raises_config_error(path):
    with pytest.raises(ConfigError):
        _load(path)


def test_hash_embedder_similarity_and_determinism():
    emb = HashEmbedder(dim=64)
    (a, b, c, e), usage = emb.embed(
        ["obblighi del fornitore", "obblighi del fornitore cloud", "zebra giraffa", ""]
    )

    def dot(x, y):
        return sum(p * q for p, q in zip(x, y, strict=True))

    assert dot(a, b) > dot(a, c)
    assert abs(dot(a, a) - 1.0) < 1e-9 and abs(dot(e, e) - 1.0) < 1e-9
    assert emb.embed(["obblighi del fornitore"])[0][0] == a
    assert usage.calls == 1 and usage.prompt_tokens == 9


def test_hash_embedder_handles_accents():
    (v,), _ = HashEmbedder().embed(["responsabilità è così"])
    assert abs(sum(x * x for x in v) - 1.0) < 1e-9


def test_citing_chat_cites_first_bracketed_uuid():
    u1, u2 = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"
    msgs = [
        {"role": "system", "content": "no cite 33333333-3333-3333-3333-333333333333"},
        {"role": "user", "content": f"[{u1}] text [{u2}]"},
    ]
    result, usage = CitingChat().complete_json(msgs, Answer)
    assert result.citations == [u1] and usage.calls == 1
    assert CitingChat().complete_json(MSGS, Answer)[0].citations == []


def test_scripted_chat_dict_str_and_exhaustion():
    chat_ = ScriptedChat([{"answer": "a", "citations": []}])
    chat_.responses.append('{"answer": "b", "citations": ["x"]}')
    assert chat_.complete_json(MSGS, Answer)[0].answer == "a"
    assert chat_.complete_json(MSGS, Answer)[0].citations == ["x"]
    assert chat_.calls == 2 and chat_.received == [MSGS, MSGS]
    with pytest.raises(AssertionError):
        chat_.complete_json(MSGS, Answer)


def status_handler(code):
    def handler(_request):
        return httpx.Response(code, json={"error": {"message": "Incorrect API key provided"}})

    return handler


def client_with(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def roundtrip(err):
    return pickle.loads(pickle.dumps(err))


def test_embedder_401_becomes_picklable_inference_error():
    emb = OpenAIEmbedder("http://x/v1", "sk-secret", "m", 4, 2, client_with(status_handler(401)))
    with pytest.raises(InferenceError, match=r"embedding endpoint error: 401 .*Incorrect") as ei:
        emb.embed(["a"])
    assert "sk-secret" not in str(ei.value)
    assert str(roundtrip(ei.value)) == str(ei.value)


def test_chat_401_becomes_picklable_inference_error():
    c = OpenAIChat("http://x/v1", "sk-secret", "m", http_client=client_with(status_handler(401)))
    with pytest.raises(InferenceError, match=r"chat endpoint error: 401 .*Incorrect") as ei:
        c.complete_json(MSGS, Answer)
    assert "sk-secret" not in str(ei.value)
    assert str(roundtrip(ei.value)) == str(ei.value)


def _refuse(request):
    raise httpx.ConnectError("refused", request=request)


def test_embedder_connection_error_becomes_inference_error():
    emb = OpenAIEmbedder("http://x/v1", "", "m", 4, 2, client_with(_refuse))
    with pytest.raises(InferenceError, match="embedding endpoint error"):
        emb.embed(["a"])


def test_chat_connection_error_becomes_inference_error():
    c = OpenAIChat("http://x/v1", "", "m", http_client=client_with(_refuse))
    with pytest.raises(InferenceError, match="chat endpoint error"):
        c.complete_json(MSGS, Answer)


def test_chat_empty_choices_is_invalid_output():
    def handler(_body, _n):
        return {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": []}

    with pytest.raises(LLMOutputError):
        chat(Mock(handler)).complete_json(MSGS, Answer)


def test_embedder_wrong_vector_count_raises_inference_error():
    def handler(body, _n):
        data = [{"object": "embedding", "index": 0, "embedding": [1.0] * 4}]
        return {"object": "list", "model": "m", "data": data, "usage": {}}

    with pytest.raises(InferenceError, match="1 vectors for 2 inputs"):
        embedder(Mock(handler), batch_size=8).embed(["a", "b"])


@pytest.mark.parametrize(
    "cls", [InferenceError, LLMOutputError, ConfigError, SourceError, NotFoundError]
)
def test_glossator_errors_survive_pickle(cls):
    err = roundtrip(cls("something broke"))
    assert type(err) is cls and str(err) == "something broke"


UUID_A = "11111111-1111-1111-1111-111111111111"
SEARCH_SPEC = ToolSpec(
    name="search",
    description="Search the corpus",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
)


def tool_call_response(name, arguments):
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_complete_tools_sends_tools_and_parses_calls():
    mock = Mock(lambda body, n: tool_call_response("search", {"query": "consenso"}))
    turn, usage = chat(mock).complete_tools(MSGS, [SEARCH_SPEC])
    assert mock.requests[0]["tools"][0]["function"]["name"] == "search"
    assert mock.requests[0]["tools"][0]["type"] == "function"
    assert mock.requests[0]["tool_choice"] == "auto"
    assert turn.tool_calls[0].name == "search" and turn.tool_calls[0].id == "c1"
    assert json.loads(turn.tool_calls[0].arguments) == {"query": "consenso"}
    assert usage == Usage(10, 5, 1)
    pickle.loads(pickle.dumps(turn))


def test_complete_tools_plain_content_turn():
    mock = Mock(chat_handler("just text"))
    turn, _ = chat(mock).complete_tools(MSGS, [SEARCH_SPEC])
    assert turn.content == "just text" and turn.tool_calls == []


def test_tools_rejected_by_endpoint_is_config_error():
    mock = Mock(lambda body, n: (400, {"error": {"message": "tools not supported"}}))
    with pytest.raises(ConfigError, match="tool calling") as ei:
        chat(mock).complete_tools(MSGS, [SEARCH_SPEC])
    assert "tools not supported" in str(ei.value) and "'m'" in str(ei.value)
    assert str(roundtrip(ei.value)) == str(ei.value)


def test_tool_call_with_null_id_and_arguments_is_tolerated():
    def handler(body, n):
        out = tool_call_response("search", {})
        call = out["choices"][0]["message"]["tool_calls"][0]
        call["id"], call["function"]["arguments"] = None, None
        return out

    turn, _ = chat(Mock(handler)).complete_tools(MSGS, [SEARCH_SPEC])
    assert turn.tool_calls[0].id == "call_0" and turn.tool_calls[0].arguments == "{}"


def test_400_after_tool_results_is_not_blamed_on_tool_calling():
    mock = Mock(lambda body, n: (400, {"error": {"message": "context length exceeded"}}))
    msgs = [*MSGS, tool_message("c1", "result")]
    with pytest.raises(InferenceError, match="context length exceeded") as ei:
        chat(mock).complete_tools(msgs, [SEARCH_SPEC])
    assert not isinstance(ei.value, ConfigError)


def test_tools_other_api_error_is_inference_error():
    c = OpenAIChat("http://x/v1", "", "m", http_client=client_with(status_handler(401)))
    with pytest.raises(InferenceError, match="chat endpoint error: 401"):
        c.complete_tools(MSGS, [SEARCH_SPEC])


def test_assistant_turn_to_message():
    call = ToolCall(id="c1", name="search", arguments='{"query":"x"}')
    assert AssistantTurn(tool_calls=[call]).to_message() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "search", "arguments": '{"query":"x"}'},
            }
        ],
    }
    assert AssistantTurn(content="hi").to_message() == {"role": "assistant", "content": "hi"}


def test_tool_message():
    assert tool_message("c", "r") == {"role": "tool", "tool_call_id": "c", "content": "r"}


def test_citing_chat_searches_then_answers():
    chat_ = CitingChat()
    first, _ = chat_.complete_tools(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "Question: consenso\nx"}],
        [],
    )
    assert first.tool_calls[0].name == "search"
    assert json.loads(first.tool_calls[0].arguments) == {"query": "consenso", "mode": "hybrid"}
    msgs = [{"role": "user", "content": "Question: q"}, tool_message("c", f"[{UUID_A}] Art. 6")]
    second, _ = chat_.complete_tools(msgs, [])
    assert second.tool_calls[0].name == "answer"
    assert json.loads(second.tool_calls[0].arguments) == {
        "text": "fake answer",
        "citations": [UUID_A],
    }
    third, _ = chat_.complete_tools([*msgs[:1], tool_message("c", "nothing")], [])
    assert json.loads(third.tool_calls[0].arguments)["citations"] == []


def test_scripted_chat_complete_tools():
    chat_ = ScriptedChat(
        [
            {"content": None, "tool_calls": [{"name": "search", "arguments": {"query": "q"}}]},
            {
                "content": "t",
                "tool_calls": [{"name": "answer", "arguments": "{}", "id": "z"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
        ]
    )
    msgs = [{"role": "user", "content": "q"}]
    t1, u1 = chat_.complete_tools(msgs, [SEARCH_SPEC])
    msgs.append({"role": "assistant", "content": "later"})
    assert t1.tool_calls[0].id == "call_0_0"
    assert json.loads(t1.tool_calls[0].arguments) == {"query": "q"}
    assert u1 == Usage(1, 1, 1)
    t2, u2 = chat_.complete_tools(msgs, [])
    assert t2.tool_calls[0].id == "z" and t2.tool_calls[0].arguments == "{}"
    assert u2 == Usage(7, 3, 1)
    assert chat_.received[0] == [{"role": "user", "content": "q"}]
    assert chat_.received_tools == [[SEARCH_SPEC], []]
    with pytest.raises(AssertionError):
        chat_.complete_tools(msgs, [])


def test_scripted_chat_complete_json_usage_and_copy():
    chat_ = ScriptedChat(
        [{"answer": "a", "citations": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}]
    )
    msgs = list(MSGS)
    _, usage = chat_.complete_json(msgs, Answer)
    msgs.append({"role": "user", "content": "more"})
    assert usage == Usage(4, 2, 1) and chat_.received == [MSGS]


EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


def test_extra_body_is_sent_with_json_completions():
    mock = Mock(chat_handler('{"answer": "hi", "citations": []}'))
    c = OpenAIChat("http://x/v1", "", "m", http_client=mock.client, extra_body=EXTRA)
    c.complete_json(MSGS, Answer)
    assert mock.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_extra_body_is_sent_with_tool_completions():
    mock = Mock(chat_handler("plain text"))
    c = OpenAIChat("http://x/v1", "", "m", http_client=mock.client, extra_body=EXTRA)
    c.complete_tools(MSGS, [ToolSpec(name="t", description="d", parameters={"type": "object"})])
    assert mock.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_no_extra_body_by_default():
    mock = Mock(chat_handler('{"answer": "hi", "citations": []}'))
    chat(mock).complete_json(MSGS, Answer)
    assert "chat_template_kwargs" not in mock.requests[0]


def test_model_clients_have_a_bounded_timeout():
    s = settings_with()
    assert s.llm_timeout_s == 180
    assert get_chat_model(s)._client.timeout.read == 180  # type: ignore[attr-defined]
    assert get_embedder(s)._client.timeout.read == 180  # type: ignore[attr-defined]
    s = settings_with(LLM_TIMEOUT_S="60")
    assert get_chat_model(s)._client.timeout.read == 60  # type: ignore[attr-defined]
    assert get_chat_model(s)._client.timeout.connect == 10  # type: ignore[attr-defined]
