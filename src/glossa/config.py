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
    data_dir: Path = Field(default=Path("data"), validation_alias="GLOSSA_DATA_DIR")
    embed_batch_size: int = 64
    ingest_concurrency: int = 2
    context_concurrency: int = Field(default=4, ge=1)
    rerank_provider: Literal["local", "remote"] = "local"
    rerank_model: str = "jinaai/jina-reranker-v2-base-multilingual"
    rerank_base_url: str | None = None
    rerank_api_key: str = ""
    eval_concurrency: int = Field(default=2, ge=1)
    eval_rate_limit: int | None = Field(default=None, ge=1)
    eval_judge_model: str | None = None
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None, validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    otel_service_name: str = Field(default="glossa", validation_alias="OTEL_SERVICE_NAME")
    chat_factory: str | None = Field(default=None, validation_alias="GLOSSA_CHAT_FACTORY")
    embedder_factory: str | None = Field(default=None, validation_alias="GLOSSA_EMBEDDER_FACTORY")
    reranker_factory: str | None = Field(default=None, validation_alias="GLOSSA_RERANKER_FACTORY")


@lru_cache
def get_settings() -> Settings:
    return Settings()
