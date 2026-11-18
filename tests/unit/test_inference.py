import json

import httpx
import pytest
from pydantic import BaseModel
from tests.fakes import CitingChat, HashEmbedder, ScriptedChat

from kiwi.config import Settings
from kiwi.errors import ConfigError, LLMOutputError
from kiwi.inference.base import Usage
from kiwi.inference.factory import _load, get_chat_model, get_embedder
from kiwi.inference.openai_compat import OpenAIChat, OpenAIEmbedder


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
        return httpx.Response(200, json=self._handler(body, len(self.requests)))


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
        KIWI_EMBEDDER_FACTORY="tests.fakes:fake_embedder_factory",
        KIWI_CHAT_FACTORY="tests.fakes:fake_chat_factory",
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
