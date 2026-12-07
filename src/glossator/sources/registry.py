"""Dispatch a source string (``eurlex:``, ``file:``, ``hotpotqa:``) to its fetcher and parser."""

from pathlib import Path

from glossator.domain import Language, ParsedDocument
from glossator.errors import SourceError
from glossator.parsing.eurlex import parse_eurlex
from glossator.parsing.hotpotqa import parse_hotpotqa
from glossator.sources.eurlex import fetch_source
from glossator.sources.hotpotqa import fetch_hotpotqa

_HOTPOTQA = "hotpotqa:"


def fetch_raw(source: str, language: Language, data_dir: Path) -> str:
    if source.startswith(_HOTPOTQA):
        value = source.removeprefix(_HOTPOTQA)
        if not value.isdecimal():
            raise SourceError(f"invalid source {source!r}; use 'hotpotqa:<n>'")
        return fetch_hotpotqa(int(value), data_dir)
    return fetch_source(source, language)


def parse_raw(source: str, raw: str) -> ParsedDocument:
    if source.startswith(_HOTPOTQA):
        return parse_hotpotqa(raw)
    return parse_eurlex(raw)


def has_legal_refs(source: str) -> bool:
    return not source.startswith(_HOTPOTQA)
