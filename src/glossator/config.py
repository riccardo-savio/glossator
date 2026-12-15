from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    llm_base_url: str
    llm_api_key: str = ""
    llm_model: str
    embed_base_url: str
    embed_api_key: str = ""
    embed_model: str
    embed_dim: int
    data_dir: Path = Field(default=Path("data"), validation_alias="GLOSSATOR_DATA_DIR")
    embed_batch_size: int = 64
    # Seconds to wait for a chat or embedding response (connect: 10 s), per attempt.
    llm_timeout_s: float = Field(default=180, gt=0)
    ingest_concurrency: int = 2
    context_concurrency: int = Field(default=4, ge=1)
    rerank_provider: Literal["local", "remote"] = "local"
    rerank_model: str = "jinaai/jina-reranker-v2-base-multilingual"
    rerank_base_url: str | None = None
    rerank_api_key: str = ""
    eval_concurrency: int = Field(default=2, ge=1)
    eval_rate_limit: int | None = Field(default=None, ge=1)
    eval_judge_model: str | None = None
    router_provider: Literal["chat", "systemone"] = "chat"
    router_model: str | None = None
    router_base_url: str | None = None
    router_api_key: str | None = None
    router_extra_body: dict | None = None
    router_agent_threshold: float = Field(default=0.4, ge=0, le=1)
    # Seconds to wait for a response; a router call is short and falls back to the agent.
    router_timeout_s: float = Field(default=30, gt=0)
    # Strategy long-context: the most tokens (estimated) the whole corpus may take in one call.
    long_context_max_tokens: int = Field(default=400_000, gt=0)
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None, validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    otel_service_name: str = Field(default="glossator", validation_alias="OTEL_SERVICE_NAME")
    web_dir: Path | None = Field(default=None, validation_alias="GLOSSATOR_WEB_DIR")
    chat_factory: str | None = Field(default=None, validation_alias="GLOSSATOR_CHAT_FACTORY")
    embedder_factory: str | None = Field(
        default=None, validation_alias="GLOSSATOR_EMBEDDER_FACTORY"
    )
    reranker_factory: str | None = Field(
        default=None, validation_alias="GLOSSATOR_RERANKER_FACTORY"
    )
    router_factory: str | None = Field(default=None, validation_alias="GLOSSATOR_ROUTER_FACTORY")


@lru_cache
def get_settings() -> Settings:
    return Settings()
