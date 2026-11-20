class GlossaError(Exception):
    """Base class for all glossa errors."""


class ConfigError(GlossaError):
    """Invalid or inconsistent configuration."""


class SourceError(GlossaError):
    """A document source could not be read or parsed."""


class LLMOutputError(GlossaError):
    """The LLM returned output that could not be used.

    ``usage`` (a ``glossa.inference.base.Usage``) is what the failed attempts consumed, if known.
    """

    def __init__(self, message: str, usage: object | None = None):
        super().__init__(message)
        self.usage = usage


class NotFoundError(GlossaError):
    """A requested entity does not exist."""


class InferenceError(GlossaError):
    """The chat or embedding endpoint failed or returned an unusable response."""
