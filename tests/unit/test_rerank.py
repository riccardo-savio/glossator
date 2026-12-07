import json
import pickle
import uuid

import pytest
from fastembed.rerank.cross_encoder import TextCrossEncoder
from tests.fakes import OverlapReranker

from glossator.config import Settings
from glossator.domain import Chunk, ScoredChunk
from glossator.errors import ConfigError, InferenceError
from glossator.inference import rerank
from glossator.inference.factory import get_reranker
from glossator.inference.rerank import LocalReranker, RemoteReranker, rerank_chunks

DEFAULT_MODEL = Settings.model_fields["rerank_model"].default


def scored(text: str) -> ScoredChunk:
    chunk = Chunk(
        id=uuid.uuid5(uuid.NAMESPACE_URL, text),
        section_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        corpus_id="c",
        profile="plain",
        ordinal=0,
        heading="H",
        text=text,
    )
    return ScoredChunk(chunk=chunk, score=0.0)


def settings(monkeypatch, **extra) -> Settings:
    env = {
        "DATABASE_URL": "postgresql://u:p@localhost:5432/glossator",
        "LLM_BASE_URL": "http://llm/v1",
        "LLM_MODEL": "m",
        "EMBED_BASE_URL": "http://emb/v1",
        "EMBED_MODEL": "e",
        "EMBED_DIM": "8",
        **extra,
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)


def test_remote_reranker_maps_scores_to_input_order(httpx_mock):
    httpx_mock.add_response(
        url="http://rr/v1/rerank",
        json={
            "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]
        },
    )
    assert RemoteReranker("http://rr/v1/", "k", "m").score("q", ["a", "b"]) == [0.2, 0.9]
    request = httpx_mock.get_request()
    assert json.loads(request.content) == {
        "model": "m",
        "query": "q",
        "documents": ["a", "b"],
        "top_n": 2,
    }
    assert request.headers["Authorization"] == "Bearer k"


def test_remote_reranker_omits_auth_header_without_key(httpx_mock):
    httpx_mock.add_response(json={"results": [{"index": 0, "relevance_score": 1.0}]})
    RemoteReranker("http://rr/v1", "", "m").score("q", ["a"])
    assert "Authorization" not in httpx_mock.get_request().headers


def test_remote_reranker_errors_are_inference_errors(httpx_mock):
    httpx_mock.add_response(status_code=500, json={"error": "boom"})
    with pytest.raises(InferenceError, match="rerank endpoint error"):
        RemoteReranker("http://rr/v1", "", "m").score("q", ["a"])
    httpx_mock.add_response(json={"results": [{"index": 0, "relevance_score": 1.0}]})
    with pytest.raises(InferenceError, match="rerank endpoint error"):
        RemoteReranker("http://rr/v1", "", "m").score("q", ["a", "b"])  # index 1 missing
    httpx_mock.add_response(
        json={
            "results": [{"index": 0, "relevance_score": 1.0}, {"index": 0, "relevance_score": 2.0}]
        }
    )
    with pytest.raises(InferenceError, match="rerank endpoint error"):
        RemoteReranker("http://rr/v1", "", "m").score("q", ["a", "b"])  # duplicate index


def test_remote_reranker_network_error_is_inference_error(httpx_mock):
    import httpx

    httpx_mock.add_exception(httpx.ConnectError("down"))
    with pytest.raises(InferenceError, match="rerank endpoint error"):
        RemoteReranker("http://rr/v1", "", "m").score("q", ["a"])


def test_rerank_chunks_orders_by_score_then_input():
    chunks = [scored("x"), scored("consenso esplicito"), scored("consenso")]
    out = rerank_chunks(OverlapReranker(), "consenso esplicito", chunks, k=2)
    assert [c.chunk.text for c in out] == ["consenso esplicito", "consenso"]
    assert [c.score for c in out] == [2.0, 1.0]


def test_rerank_chunks_ties_keep_input_order_and_empty_skips_score():
    a, b = scored("alpha"), scored("beta")
    out = rerank_chunks(OverlapReranker(), "zzz", [a, b], k=5)
    assert [c.chunk.id for c in out] == [a.chunk.id, b.chunk.id]

    class Boom:
        model = "boom"

        def score(self, query, texts):
            raise AssertionError("must not be called")

    assert rerank_chunks(Boom(), "q", [], k=3) == []


class Exploding(TextCrossEncoder):
    def __init__(self, *args, **kwargs):
        raise OSError("no network")


def test_default_local_model_is_supported_and_load_failure_is_inference_error(monkeypatch):
    names = {m["model"] for m in TextCrossEncoder.list_supported_models()}
    assert DEFAULT_MODEL in names
    monkeypatch.setattr(rerank, "_encoder_class", lambda: Exploding)
    with pytest.raises(InferenceError, match="RERANK_PROVIDER"):
        LocalReranker(DEFAULT_MODEL).score("q", ["a"])
    pickle.loads(pickle.dumps(InferenceError("x")))  # DBOS must be able to serialize it


def test_local_reranker_loads_lazily_and_scores(monkeypatch):
    built = []

    class Fake(TextCrossEncoder):
        def __init__(self, model_name):
            built.append(model_name)

        def rerank(self, query, documents):
            return iter([0.5 for _ in documents])

    monkeypatch.setattr(rerank, "_encoder_class", lambda: Fake)
    reranker = LocalReranker(DEFAULT_MODEL)
    assert built == []
    assert reranker.score("q", ["a", "b"]) == [0.5, 0.5]
    reranker.score("q", ["a"])
    assert built == [DEFAULT_MODEL]


def test_local_reranker_scoring_failure_is_inference_error(monkeypatch):
    class Broken(TextCrossEncoder):
        def __init__(self, model_name):
            pass

        def rerank(self, query, documents):
            raise RuntimeError("onnx exploded")

    monkeypatch.setattr(rerank, "_encoder_class", lambda: Broken)
    with pytest.raises(InferenceError, match="onnx exploded") as info:
        LocalReranker(DEFAULT_MODEL).score("q", ["a"])
    assert info.value.__cause__ is None
    pickle.loads(pickle.dumps(info.value))


def test_unknown_local_model_is_config_error(monkeypatch):
    with pytest.raises(ConfigError, match="jina-reranker-v2-base-multilingual"):
        LocalReranker("nope/not-a-model")
    with pytest.raises(ConfigError):
        get_reranker(settings(monkeypatch, RERANK_MODEL="nope/not-a-model"))


def test_get_reranker_remote_requires_base_url(monkeypatch):
    with pytest.raises(ConfigError, match="RERANK_BASE_URL"):
        get_reranker(settings(monkeypatch, RERANK_PROVIDER="remote"))
    remote = get_reranker(
        settings(monkeypatch, RERANK_PROVIDER="remote", RERANK_BASE_URL="http://rr/v1")
    )
    assert isinstance(remote, RemoteReranker)


def test_get_reranker_local_is_memoized_and_factory_override_wins(monkeypatch):
    s = settings(monkeypatch)
    assert get_reranker(s) is get_reranker(s)
    s = settings(monkeypatch, GLOSSATOR_RERANKER_FACTORY="tests.fakes:fake_reranker_factory")
    assert isinstance(get_reranker(s), OverlapReranker)


def test_cli_start_does_not_load_onnxruntime():
    """fastembed (and onnxruntime, which logs device warnings) loads only for the local reranker."""
    import subprocess
    import sys

    code = (
        "import sys, glossator.cli; print('fastembed' in sys.modules, 'onnxruntime' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"
