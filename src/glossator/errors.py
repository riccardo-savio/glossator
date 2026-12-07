class GlossatorError(Exception):
    """Base class for all glossator errors."""


class ConfigError(GlossatorError):
    """Invalid or inconsistent configuration."""


class SourceError(GlossatorError):
    """A document source could not be read or parsed."""


class LLMOutputError(GlossatorError):
    """The LLM returned output that could not be used.

    ``usage`` (a ``glossator.inference.base.Usage``) is what the failed attempts consumed, if known.
    """

    def __init__(self, message: str, usage: object | None = None):
        super().__init__(message)
        self.usage = usage


class NotFoundError(GlossatorError):
    """A requested entity does not exist."""


class InferenceError(GlossatorError):
    """The chat or embedding endpoint failed or returned an unusable response."""
