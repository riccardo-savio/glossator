import pytest
from pydantic import ValidationError

from glossa.config import Settings


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/glossa")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBED_BASE_URL", "http://emb/v1")
    monkeypatch.setenv("EMBED_MODEL", "e")
    monkeypatch.setenv("EMBED_DIM", "1024")
    s = Settings(_env_file=None)
    assert s.embed_dim == 1024 and s.embed_batch_size == 64 and s.ingest_concurrency == 2
    assert s.chat_factory is None and s.embedder_factory is None


def test_settings_factory_overrides(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/glossa")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBED_BASE_URL", "http://emb/v1")
    monkeypatch.setenv("EMBED_MODEL", "e")
    monkeypatch.setenv("EMBED_DIM", "8")
    monkeypatch.setenv("GLOSSA_CHAT_FACTORY", "pkg.mod:make_chat")
    monkeypatch.setenv("GLOSSA_EMBEDDER_FACTORY", "pkg.mod:make_emb")
    s = Settings(_env_file=None)
    assert s.chat_factory == "pkg.mod:make_chat"
    assert s.embedder_factory == "pkg.mod:make_emb"


def test_settings_missing_embed_dim_fails(monkeypatch):
    monkeypatch.delenv("EMBED_DIM", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("name", ["CONTEXT_CONCURRENCY", "EVAL_CONCURRENCY", "EVAL_RATE_LIMIT"])
def test_settings_reject_zero_concurrency_and_rate_limit(monkeypatch, name):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/glossa")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBED_BASE_URL", "http://emb/v1")
    monkeypatch.setenv("EMBED_MODEL", "e")
    monkeypatch.setenv("EMBED_DIM", "8")
    monkeypatch.setenv(name, "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
