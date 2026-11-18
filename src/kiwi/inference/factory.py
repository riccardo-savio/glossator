import importlib
from collections.abc import Callable

from kiwi.config import Settings
from kiwi.errors import ConfigError
from kiwi.inference.base import ChatModel, Embedder
from kiwi.inference.openai_compat import OpenAIChat, OpenAIEmbedder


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
    return OpenAIChat(settings.llm_base_url, settings.llm_api_key, settings.llm_model)


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedder_factory:
        return _load(settings.embedder_factory)(settings)
    return OpenAIEmbedder(
        settings.embed_base_url,
        settings.embed_api_key,
        settings.embed_model,
        settings.embed_dim,
        settings.embed_batch_size,
    )
