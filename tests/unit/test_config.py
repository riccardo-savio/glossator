import pytest
from pydantic import ValidationError

from glossator.config import Settings


def test_settings_read_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/glossator")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBED_BASE_URL", "http://emb/v1")
    monkeypatch.setenv("EMBED_MODEL", "e")
    monkeypatch.setenv("EMBED_DIM", "1024")
    s = Settings(_env_file=None)
    assert s.embed_dim == 1024 and s.embed_batch_size == 64 and s.ingest_concurrency == 2
    assert s.chat_factory is None and s.embedder_factory is None


def test_settings_factory_overrides(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/glossator")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBED_BASE_URL", "http://emb/v1")
    monkeypatch.setenv("EMBED_MODEL", "e")
    monkeypatch.setenv("EMBED_DIM", "8")
    monkeypatch.setenv("GLOSSATOR_CHAT_FACTORY", "pkg.mod:make_chat")
    monkeypatch.setenv("GLOSSATOR_EMBEDDER_FACTORY", "pkg.mod:make_emb")
    s = Settings(_env_file=None)
    assert s.chat_factory == "pkg.mod:make_chat"
    assert s.embedder_factory == "pkg.mod:make_emb"


def test_settings_missing_embed_dim_fails(monkeypatch):
    monkeypatch.delenv("EMBED_DIM", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("name", ["CONTEXT_CONCURRENCY", "EVAL_CONCURRENCY", "EVAL_RATE_LIMIT"])
def test_settings_reject_zero_concurrency_and_rate_limit(monkeypatch, name):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/glossator")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBED_BASE_URL", "http://emb/v1")
    monkeypatch.setenv("EMBED_MODEL", "e")
    monkeypatch.setenv("EMBED_DIM", "8")
    monkeypatch.setenv(name, "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def _base_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/glossator")
    monkeypatch.setenv("LLM_BASE_URL", "http://llm/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("EMBED_BASE_URL", "http://emb/v1")
    monkeypatch.setenv("EMBED_MODEL", "e")
    monkeypatch.setenv("EMBED_DIM", "8")
    for name in (
        "ROUTER_PROVIDER",
        "ROUTER_MODEL",
        "ROUTER_BASE_URL",
        "ROUTER_API_KEY",
        "ROUTER_EXTRA_BODY",
        "ROUTER_AGENT_THRESHOLD",
        "GLOSSATOR_ROUTER_FACTORY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_router_settings_defaults(monkeypatch):
    _base_env(monkeypatch)
    s = Settings(_env_file=None)
    assert s.router_provider == "chat" and s.router_agent_threshold == 0.4
    assert s.router_model is None and s.router_base_url is None and s.router_api_key is None
    assert s.router_extra_body is None and s.router_factory is None


def test_router_settings_read_env(monkeypatch):
    _base_env(monkeypatch)
    monkeypatch.setenv("ROUTER_PROVIDER", "systemone")
    monkeypatch.setenv("ROUTER_EXTRA_BODY", '{"a": 1}')
    monkeypatch.setenv("ROUTER_AGENT_THRESHOLD", "0.3")
    monkeypatch.setenv("GLOSSATOR_ROUTER_FACTORY", "pkg.mod:make_router")
    s = Settings(_env_file=None)
    assert s.router_provider == "systemone" and s.router_extra_body == {"a": 1}
    assert s.router_agent_threshold == 0.3 and s.router_factory == "pkg.mod:make_router"


@pytest.mark.parametrize("value", ["1.5", "-0.1"])
def test_router_threshold_out_of_range_is_rejected(monkeypatch, value):
    _base_env(monkeypatch)
    monkeypatch.setenv("ROUTER_AGENT_THRESHOLD", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_long_context_max_tokens_default_and_validation(monkeypatch):
    for key, value in {
        "DATABASE_URL": "postgresql://u:p@localhost:5432/glossator",
        "LLM_BASE_URL": "http://llm/v1",
        "LLM_MODEL": "m",
        "EMBED_BASE_URL": "http://emb/v1",
        "EMBED_MODEL": "e",
        "EMBED_DIM": "8",
    }.items():
        monkeypatch.setenv(key, value)
    assert Settings(_env_file=None).long_context_max_tokens == 400_000
    monkeypatch.setenv("LONG_CONTEXT_MAX_TOKENS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
