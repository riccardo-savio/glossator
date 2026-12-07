"""Fetch the raw HTML of a source: an EUR-Lex act or a local file.

Nothing is saved: the HTML is returned or a ``SourceError`` is raised.
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import httpx

from glossator.domain import Language
from glossator.errors import SourceError
from glossator.parsing.eurlex import parse_eurlex

_EURLEX_URL = "https://eur-lex.europa.eu/legal-content/{lang}/TXT/HTML/?uri=CELEX:{celex}"
_TIMEOUT_SECONDS = 30
_MANUAL_HINT = (
    "download the page manually from EUR-Lex (browser, 'Save as' HTML) "
    "and ingest it with a 'file:<path>' source"
)


def _user_agent() -> str:
    try:
        return f"glossator/{version('glossator')}"
    except PackageNotFoundError:
        return "glossator/unknown"


def _fetch_eurlex(celex: str, language: Language) -> str:
    url = _EURLEX_URL.format(lang=language.upper(), celex=celex)
    try:
        response = httpx.get(
            url,
            headers={"User-Agent": _user_agent()},
            timeout=_TIMEOUT_SECONDS,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        raise SourceError(f"could not fetch {url}: {exc}; {_MANUAL_HINT}") from exc
    if response.status_code != 200:
        raise SourceError(f"{url} returned HTTP {response.status_code}; {_MANUAL_HINT}")
    return response.text


def _read_file(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise SourceError(f"{path} is not UTF-8 text: save the page as UTF-8 HTML") from exc
    except OSError as exc:
        raise SourceError(f"could not read {path}: {exc}") from exc


def fetch_source(source: str, language: Language) -> str:
    """Return the HTML for ``eurlex:<CELEX>`` or ``file:<path>``.

    Raises ``SourceError`` for an unknown scheme, an HTTP failure, or HTML that contains
    no articles (typically a JavaScript challenge page instead of the act).
    """
    scheme, _, value = source.partition(":")
    if scheme == "eurlex" and value:
        html = _fetch_eurlex(value, language)
    elif scheme == "file" and value:
        html = _read_file(value)
    else:
        raise SourceError(f"unknown source {source!r}; use 'eurlex:<CELEX>' or 'file:<path>'")
    try:
        has_articles = any(s.kind == "article" for s in parse_eurlex(html).sections)
    except (AttributeError, IndexError, KeyError) as exc:
        raise SourceError(
            f"{source!r} does not have the expected EUR-Lex structure ({exc!r}); {_MANUAL_HINT}"
        ) from exc
    if not has_articles:
        raise SourceError(f"{source!r} contains no articles; {_MANUAL_HINT}")
    return html
