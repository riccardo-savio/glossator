import importlib
from collections.abc import Callable
from functools import cache

from glossator.config import Settings
from glossator.errors import ConfigError
from glossator.inference.base import ChatModel, Embedder
from glossator.inference.openai_compat import OpenAIChat, OpenAIEmbedder
from glossator.inference.rerank import LocalReranker, RemoteReranker, Reranker
from glossator.routing import ChatRouter, Router, SystemOneRouter


def _load(path: str) -> Callable:
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ConfigError(f"Invalid factory path {path!r}: expected 'module:callable'")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(f"Cannot import factory module {module_name!r}: {exc}") from exc
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise ConfigError(f"Factory {attr!r} not found in module {module_name!r}") from exc


def get_chat_model(settings: Settings) -> ChatModel:
    if settings.chat_factory:
        return _load(settings.chat_factory)(settings)
    return OpenAIChat(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        timeout_s=settings.llm_timeout_s,
    )


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedder_factory:
        return _load(settings.embedder_factory)(settings)
    return OpenAIEmbedder(
        settings.embed_base_url,
        settings.embed_api_key,
        settings.embed_model,
        settings.embed_dim,
        settings.embed_batch_size,
        timeout_s=settings.llm_timeout_s,
    )


@cache
def _local_reranker(model: str) -> LocalReranker:
    return LocalReranker(model)


def get_reranker(settings: Settings) -> Reranker:
    if settings.reranker_factory:
        return _load(settings.reranker_factory)(settings)
    if settings.rerank_provider == "remote":
        if not settings.rerank_base_url:
            raise ConfigError("RERANK_PROVIDER=remote requires RERANK_BASE_URL")
        return RemoteReranker(
            settings.rerank_base_url, settings.rerank_api_key, settings.rerank_model
        )
    return _local_reranker(settings.rerank_model)


def router_label(settings: Settings) -> str:
    """Names the configured router: ``chat <model>``, ``systemone <model> <threshold>``, or the
    factory path. Recorded with each decision so that evals can tell routers apart."""
    if settings.router_factory:
        return settings.router_factory
    model = settings.router_model or settings.llm_model
    if settings.router_provider == "systemone":
        return f"systemone {model} {settings.router_agent_threshold:g}"
    return f"chat {model}"


def get_router(settings: Settings) -> Router:
    """The router of the auto strategy; ``ROUTER_*`` values left unset fall back to ``LLM_*``.

    The LLM key follows only the LLM URL: a router on another host gets ``ROUTER_API_KEY`` or
    no key, never the LLM's. A router call is short and a failure routes to the agent, so it
    gets its own timeout and no retries.
    """
    if settings.router_factory:
        return _load(settings.router_factory)(settings)
    base_url = settings.router_base_url or settings.llm_base_url
    if settings.router_api_key is not None:
        api_key = settings.router_api_key
    elif settings.router_base_url is None:
        api_key = settings.llm_api_key
    else:
        api_key = ""
    model = settings.router_model or settings.llm_model
    timeout_s = settings.router_timeout_s
    if settings.router_provider == "systemone":
        return SystemOneRouter(
            base_url, api_key, model, settings.router_agent_threshold, timeout_s=timeout_s
        )
    chat = OpenAIChat(
        base_url,
        api_key,
        model,
        extra_body=settings.router_extra_body,
        timeout_s=timeout_s,
        max_retries=0,
    )
    return ChatRouter(chat)
