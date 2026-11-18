class KiwiError(Exception):
    """Base class for all kiwi errors."""


class ConfigError(KiwiError):
    """Invalid or inconsistent configuration."""


class SourceError(KiwiError):
    """A document source could not be read or parsed."""


class LLMOutputError(KiwiError):
    """The LLM returned output that could not be used."""


class NotFoundError(KiwiError):
    """A requested entity does not exist."""


class InferenceError(KiwiError):
    """The chat or embedding endpoint failed or returned an unusable response."""
