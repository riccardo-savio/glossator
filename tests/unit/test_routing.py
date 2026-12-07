import json
import pickle

import httpx
import pytest
from tests.fakes import ScriptedChat

from glossator.config import Settings
from glossator.errors import InferenceError, LLMOutputError
from glossator.inference.base import Usage
from glossator.inference.factory import get_router, router_label
from glossator.routing import ChatRouter, RouteSignals, SystemOneRouter

SIGNALS = RouteSignals(
    headings=["Articolo 61, paragrafo 8", "Articolo 61, paragrafo 1"],
    uncovered=["Articolo 66, paragrafo 2"],
)


def test_chat_router_returns_model_choice():
    chat = ScriptedChat([{"route": "agent", "reason": "manca l'art. 66"}])
    info = ChatRouter(chat).decide("Quale maggioranza?", SIGNALS, "it")
    assert info.route == "agent" and info.reason == "manca l'art. 66"
    assert info.p_agent is None and info.usage == Usage(1, 1, 1)


def test_chat_router_prompt_lists_headings_and_uncovered_and_language():
    chat = ScriptedChat([{"route": "answer", "reason": "ok"}])
    ChatRouter(chat).decide("Quale maggioranza?", SIGNALS, "it")
    text = "\n".join(m["content"] for m in chat.received[0])
    assert "Quale maggioranza?" in text
    assert "Articolo 61, paragrafo 8" in text and "Articolo 66, paragrafo 2" in text
    assert "Italian" in text


def test_chat_router_says_when_nothing_is_uncovered():
    chat = ScriptedChat([{"route": "answer", "reason": "ok"}])
    ChatRouter(chat).decide("Q?", RouteSignals(headings=["H"], uncovered=[]), "en")
    assert "none" in chat.received[0][-1]["content"].lower()


def s1_answers(p_agent: float, coverage: float = 1.2, linking: float = 0.91) -> dict:
    return {
        "model": "wald-4b-vllm",
        "answers": {
            "route": {
                "type": "choice",
                "probabilities": {"answer": 1 - p_agent, "agent": p_agent},
                "choice": "agent" if p_agent >= 0.5 else "answer",
                "confidence": max(p_agent, 1 - p_agent),
            },
            "coverage": {"type": "score", "score": coverage, "confidence": 0.4},
            "linking": {"type": "noul", "noul": linking, "confidence": linking},
        },
        "usage": {"input_tokens": 465, "output_tokens": 0},
    }


class S1Mock:
    def __init__(self, status: int, payload: dict | str):
        self.requests: list[httpx.Request] = []
        self.status, self.payload = status, payload
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if isinstance(self.payload, str):
            return httpx.Response(self.status, text=self.payload)
        return httpx.Response(self.status, json=self.payload)


def s1_router(mock: S1Mock, threshold: float = 0.5) -> SystemOneRouter:
    return SystemOneRouter(
        "https://gateway.example/v1", "tok", "wald-4b", threshold, http_client=mock.client
    )


def test_systemone_request_shape():
    mock = S1Mock(200, s1_answers(0.6))
    s1_router(mock).decide("Quale maggioranza?", SIGNALS, "it")
    req = mock.requests[0]
    assert str(req.url) == "https://gateway.example/v1/systemone"
    assert req.headers["authorization"] == "Bearer tok"
    body = json.loads(req.content)
    assert body["model"] == "wald-4b"
    assert "Quale maggioranza?" in body["state"] and "Articolo 66, paragrafo 2" in body["state"]
    assert set(body["questions"]) == {"route", "coverage", "linking"}
    assert set(body["questions"]["route"]["criteria"]) == {"answer", "agent"}
    assert body["questions"]["coverage"]["type"] == "score"
    assert body["questions"]["linking"]["type"] == "noul"


@pytest.mark.parametrize(("threshold", "route"), [(0.5, "agent"), (0.7, "answer")])
def test_systemone_router_applies_threshold(threshold, route):
    info = s1_router(S1Mock(200, s1_answers(0.6)), threshold).decide("Q?", SIGNALS, "it")
    assert info.route == route and info.p_agent == pytest.approx(0.6)
    assert info.usage == Usage(prompt_tokens=465, completion_tokens=0, calls=1)


def test_systemone_reason_format():
    info = s1_router(S1Mock(200, s1_answers(0.82))).decide("Q?", SIGNALS, "it")
    assert info.reason == "route: agent 0.82 · coverage 1.2/3 · linking 0.91"


def test_systemone_http_error_is_picklable_inference_error_without_host():
    mock = S1Mock(401, {"error": {"message": "upstream provider error: status 401"}})
    with pytest.raises(InferenceError) as exc:
        s1_router(mock).decide("Q?", SIGNALS, "it")
    assert "401" in str(exc.value) and "gateway.example" not in str(exc.value)
    pickle.loads(pickle.dumps(exc.value))


def test_systemone_connection_error_is_inference_error():
    def boom(request):
        raise httpx.ConnectError("refused", request=request)

    router = SystemOneRouter(
        "https://gateway.example/v1",
        "tok",
        "wald-4b",
        0.5,
        http_client=httpx.Client(transport=httpx.MockTransport(boom)),
    )
    with pytest.raises(InferenceError):
        router.decide("Q?", SIGNALS, "it")


@pytest.mark.parametrize("payload", [{"answers": {}}, "not json", {"answers": {"route": {}}}])
def test_systemone_missing_answer_is_llm_output_error(payload):
    with pytest.raises(LLMOutputError):
        s1_router(S1Mock(200, payload)).decide("Q?", SIGNALS, "it")


def _settings(monkeypatch, **env) -> Settings:
    base = {
        "DATABASE_URL": "postgresql://u:p@localhost:5432/glossator",
        "LLM_BASE_URL": "http://llm/v1",
        "LLM_API_KEY": "llm-key",
        "LLM_MODEL": "m",
        "EMBED_BASE_URL": "http://emb/v1",
        "EMBED_MODEL": "e",
        "EMBED_DIM": "8",
    }
    for k, v in {**base, **env}.items():
        monkeypatch.setenv(k, v)
    return Settings(_env_file=None)


def test_get_router_chat_falls_back_to_llm_settings(monkeypatch):
    router = get_router(_settings(monkeypatch, ROUTER_PROVIDER="chat"))
    assert isinstance(router, ChatRouter)
    assert router.chat._model == "m"  # type: ignore[attr-defined]


def test_get_router_systemone_uses_router_settings(monkeypatch):
    s = _settings(
        monkeypatch,
        ROUTER_PROVIDER="systemone",
        ROUTER_MODEL="wald-4b",
        ROUTER_BASE_URL="http://s1/v1",
        ROUTER_AGENT_THRESHOLD="0.3",
    )
    router = get_router(s)
    assert isinstance(router, SystemOneRouter)
    assert router.model == "wald-4b" and router.threshold == 0.3


def test_get_router_factory_override(monkeypatch):
    s = _settings(monkeypatch, GLOSSATOR_ROUTER_FACTORY="tests.fakes:scripted_router_factory")
    assert type(get_router(s)).__name__ == "ScriptedRouter"


def test_chat_router_shows_excerpts_with_headings():
    chat = ScriptedChat([{"route": "answer", "reason": "ok"}])
    signals = RouteSignals(
        headings=["Andlang"], excerpts=["Andlang is a hall in Norse myth."], uncovered=[]
    )
    ChatRouter(chat).decide("Q?", signals, "en")
    assert "Andlang: Andlang is a hall in Norse myth." in chat.received[0][-1]["content"]


def test_chat_router_tells_not_to_guess_from_titles():
    chat = ScriptedChat([{"route": "answer", "reason": "ok"}])
    ChatRouter(chat).decide("Q?", SIGNALS, "en")
    assert "do not guess" in chat.received[0][0]["content"].lower()


def test_get_router_chat_has_short_timeout_and_no_retries(monkeypatch):
    router = get_router(_settings(monkeypatch, ROUTER_TIMEOUT_S="7"))
    client = router.chat._client  # type: ignore[attr-defined]
    assert client.timeout.read == 7 and client.max_retries == 0


def test_get_router_systemone_uses_router_timeout(monkeypatch):
    s = _settings(monkeypatch, ROUTER_PROVIDER="systemone", ROUTER_TIMEOUT_S="7")
    assert get_router(s)._client.timeout.read == 7  # type: ignore[attr-defined]


def test_router_key_does_not_follow_llm_key_to_another_host(monkeypatch):
    s = _settings(monkeypatch, ROUTER_PROVIDER="systemone", ROUTER_BASE_URL="http://s1/v1")
    assert get_router(s)._headers == {}  # type: ignore[attr-defined]
    chat = get_router(_settings(monkeypatch, ROUTER_PROVIDER="chat"))
    assert chat.chat._client.api_key == "not-needed"  # type: ignore[attr-defined]
    monkeypatch.delenv("ROUTER_BASE_URL")
    chat = get_router(_settings(monkeypatch, ROUTER_PROVIDER="chat"))
    assert chat.chat._client.api_key == "llm-key"  # type: ignore[attr-defined]


def test_router_key_falls_back_with_the_llm_url(monkeypatch):
    monkeypatch.delenv("ROUTER_BASE_URL", raising=False)
    s = _settings(monkeypatch, ROUTER_PROVIDER="systemone")
    assert get_router(s)._headers == {"Authorization": "Bearer llm-key"}  # type: ignore[attr-defined]


def test_router_label_names_backend_model_and_threshold(monkeypatch):
    assert router_label(_settings(monkeypatch)) == "chat m"
    s = _settings(
        monkeypatch,
        ROUTER_PROVIDER="systemone",
        ROUTER_MODEL="wald-4b",
        ROUTER_AGENT_THRESHOLD="0.7",
    )
    assert router_label(s) == "systemone wald-4b 0.7"
    s = _settings(monkeypatch, GLOSSATOR_ROUTER_FACTORY="tests.fakes:scripted_router_factory")
    assert router_label(s) == "tests.fakes:scripted_router_factory"
