"""Regex extraction of legal cross-references from Italian legislative text.

``extract_refs`` returns one :class:`ExtractedRef` per resolved target, in order of
appearance. When one mention names several targets ("articoli 13 e 14"), every target
gets its own ref and all of them carry the whole matched span as ``raw``.

Supported: ``articolo/articoli`` (lists "X e Y", ranges "da X a Y"), optionally followed
by ``paragrafo/paragrafi`` and ``lettera/lettere`` (``art-6/par-1/pt-a``); standalone
``paragrafo`` (resolved against ``current_article``, or against an explicit
"dell'articolo N" that follows); ``allegato/allegati`` with a roman numeral (trailing
"punto N" / "sezione X" ignored); ``considerando``. A mention followed by an act with a
number (``regolamento (UE) 2019/1020``, ``direttiva 95/46/CE``), "della medesima
direttiva", ``TFUE``/``TUE`` or the Charter is external with ``target_key=None``; bare
mentions of such acts are external too.

Known gaps: bare lettere with no paragraph ("lettere a) e b)") cannot be attached and are
ignored; "lettera a bis)" degrades to the paragraph; suffixes such as "articolo 6 bis"
are ignored; paragraph refs with no resolvable article are dropped; "comma" is not
modelled.

Refs are deduplicated by ``(target_key, external)``; external refs without a target are
deduplicated by ``raw`` instead.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedRef:
    raw: str
    target_key: str | None
    external: bool


_SEP = r"(?:\s*,\s*|\s+(?:e|ed|o)\s+)"
_MONTHS = (
    r"gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre"
)
# a list item is not followed by "/" (act number) nor by a month name (date)
_NUM = rf"\d+(?![\d/])(?!\s+(?i:{_MONTHS})\b)"
_NUMS = rf"{_NUM}(?:{_SEP}{_NUM})*"
_RANGE_OR_NUMS = rf"(?:da\s+\d+\s+a\s+\d+|{_NUMS})"
_ROMAN = r"[IVXL]+(?![A-Za-z])"
_ROMANS = rf"{_ROMAN}(?:{_SEP}{_ROMAN})*"
_LETTERS = rf"[a-z]\)(?:{_SEP}[a-z]\))*"

_ACT = (
    r"(?:regolamento|direttiva|decisione)(?:\s+(?:quadro|delegat[ao]|di\s+esecuzione))?"
    r"\s+(?:\([A-Za-z, ]+\)\s*)?(?:n\.\s*)?\d+/\d+(?:/[A-Z]+)?"
)
_EXT_TARGET = (
    rf"(?:{_ACT}"
    r"|(?:medesim[oa]|stess[oa])\s+(?:regolamento|direttiva|decisione|atto)"
    r"|TFUE\b|TUE\b"
    r"|trattato\s+sul\s+funzionamento\s+dell['’]Unione\s+europea"
    r"|trattato\s+sull['’]Unione\s+europea"
    r"|Carta\b(?:\s+dei\s+diritti\s+fondamentali(?:\s+dell['’]Unione\s+europea)?)?)"
)
_EXT_SUFFIX = re.compile(rf"\s*,?\s*(?:(?:del|della|dell['’]|dei|di)\s*)?{_EXT_TARGET}")
_PAR_TAIL = re.compile(rf"\s*,?\s*(?i:paragraf[oi])\s+({_NUMS})")
_LET_TAIL = re.compile(rf"\s*,?\s*(?i:lettere|lettera)\s+({_LETTERS})")
_ART_OF_PAR = re.compile(r"\s*,?\s*(?:del|dell['’])\s*(?i:articolo)\s+(\d+)")

_HEAD = re.compile(
    rf"(?P<art>\b(?i:articol[oi])\s+(?P<art_nums>{_RANGE_OR_NUMS}))"
    rf"|(?P<par>\b(?i:paragraf[oi])\s+(?P<par_nums>{_NUMS}))"
    rf"|(?P<annex>\b(?i:allegat[oi])\s+(?P<annex_nums>{_ROMANS}))"
    rf"|(?P<rec>\b(?i:considerand[oi])\s+(?P<rec_nums>{_NUMS}))"
    rf"|(?P<act>\b{_ACT})"
)
_DIGITS = re.compile(r"\d+")
_ROMAN_FIND = re.compile(_ROMAN)
_LETTER_FIND = re.compile(r"([a-z])\)")
_MAX_RANGE = 100


def _article_numbers(spec: str) -> list[str]:
    nums = _DIGITS.findall(spec)
    if spec.lstrip().lower().startswith("da") and len(nums) == 2:
        lo, hi = int(nums[0]), int(nums[1])
        if lo <= hi < lo + _MAX_RANGE:
            return [str(n) for n in range(lo, hi + 1)]
    return nums


def _paragraph_keys(article: str, pars: list[str], letters: list[str]) -> list[str]:
    keys = [f"{article}/par-{p}" for p in pars]
    if len(pars) == 1 and letters:
        return [f"{keys[0]}/pt-{ch}" for ch in letters]
    return keys


def extract_refs(text: str, current_article: str | None) -> list[ExtractedRef]:
    """Extract cross-references from ``text``.

    ``current_article`` (e.g. ``"art-6"``) resolves "paragrafo 4" with no explicit
    article. Pure function; the result is deduplicated and in order of appearance.
    """
    current = current_article.split("/")[0] if current_article else None
    found: list[ExtractedRef] = []
    pos = 0
    while (m := _HEAD.search(text, pos)) is not None:
        end = m.end()
        keys: list[str] = []
        external = False
        if m.group("act"):
            external = True
        elif m.group("art"):
            articles = [f"art-{n}" for n in _article_numbers(m.group("art_nums"))]
            pars: list[str] = []
            letters: list[str] = []
            if (pm := _PAR_TAIL.match(text, end)) is not None:
                pars = _DIGITS.findall(pm.group(1))
                end = pm.end()
                if (lm := _LET_TAIL.match(text, end)) is not None:
                    letters = _LETTER_FIND.findall(lm.group(1))
                    end = lm.end()
            if len(articles) == 1 and pars:
                keys = _paragraph_keys(articles[0], pars, letters)
            else:
                keys = articles
        elif m.group("par"):
            pars = _DIGITS.findall(m.group("par_nums"))
            letters = []
            if (lm := _LET_TAIL.match(text, end)) is not None:
                letters = _LETTER_FIND.findall(lm.group(1))
                end = lm.end()
            if (am := _ART_OF_PAR.match(text, end)) is not None:
                article: str | None = f"art-{am.group(1)}"
                end = am.end()
            else:
                article = current
            if article is not None:
                keys = _paragraph_keys(article, pars, letters)
        elif m.group("annex"):
            keys = [f"annex-{r}" for r in _ROMAN_FIND.findall(m.group("annex_nums"))]
        else:
            keys = [f"recital-{n}" for n in _DIGITS.findall(m.group("rec_nums"))]

        if not external and (xm := _EXT_SUFFIX.match(text, end)) is not None:
            external, end = True, xm.end()
        raw = text[m.start() : end]
        if external:
            found.append(ExtractedRef(raw, None, True))
        else:
            found.extend(ExtractedRef(raw, k, False) for k in keys)
        pos = end

    seen: set[tuple[str | None, bool, str | None]] = set()
    out: list[ExtractedRef] = []
    for ref in found:
        ident = (ref.target_key, ref.external, ref.raw if ref.target_key is None else None)
        if ident not in seen:
            seen.add(ident)
            out.append(ref)
    return out
