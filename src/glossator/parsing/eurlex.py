"""Structural parser for the EUR-Lex HTML rendering of EU legal acts.

Both reference documents (GDPR, AI Act) use the same markup: structural blocks are
``div`` elements identified by ``id`` (``rct_N`` recitals, ``cpt_R`` chapters,
``cpt_R.sct_N`` sections, ``art_N`` articles, ``anx_R`` annexes), paragraphs are
``div id="NNN.NNN"`` children of an article, and lettered points are single-row
two-cell tables (label cell, content cell) inside a paragraph.

The text of a section holds only its own content, never that of its child sections.
Articles without numbered paragraph blocks (e.g. definitions) keep their numbered lines,
and any tables directly inside them, in their own text.
"""

import hashlib
import re

from selectolax.lexbor import LexborHTMLParser, LexborNode

from glossator.domain import ParsedDocument, ParsedSection, SectionKind

_RECITAL = re.compile(r"rct_(\d+)")
_CHAPTER = re.compile(r"cpt_([IVXLC]+)")
_SECTION = re.compile(r"cpt_([IVXLC]+)\.sct_(\d+)")
_ARTICLE = re.compile(r"art_(\d+)")
_ANNEX = re.compile(r"anx_([IVXLC]+)")
_PARAGRAPH = re.compile(r"\d+\.\d+")
_PAR_NUMBER = re.compile(r"^(\d+)\.\s*")
_SPACES = re.compile(r"\s+")
# Heading paragraphs rendered separately from the body text.
_HEADING_CLASSES = ("oj-ti-art", "oj-doc-ti")


def _clean(node: LexborNode) -> str:
    return _SPACES.sub(" ", node.text(deep=True, separator="")).strip()


def _children(node: LexborNode) -> list[LexborNode]:
    return list(node.iter(include_text=False))


def _blocks(
    node: LexborNode, skip_ids: frozenset[str] = frozenset(), tables: bool = True
) -> list[str]:
    """Text blocks of ``node``'s own content: one per paragraph or table row."""
    blocks: list[str] = []
    for child in _children(node):
        cls = child.attributes.get("class") or ""
        if child.attributes.get("id") in skip_ids or "eli-title" in cls:
            continue
        if child.tag == "p":
            if not any(h in cls for h in _HEADING_CLASSES):
                blocks.append(_clean(child))
        elif child.tag == "table" and tables:
            for row in child.css("tr"):
                cells = [c for c in _children(row) if c.tag == "td"]
                blocks.append(" ".join(b for c in cells for b in _blocks(c)))
        elif child.tag == "div":
            blocks.extend(_blocks(child, skip_ids, tables))
    return [b for b in blocks if b]


def _heading_of(node: LexborNode) -> str:
    title = node.css_first("div.eli-title")
    return _clean(title) if title else ""


def _container_of(node: LexborNode) -> str | None:
    """Key of the nearest enclosing section or chapter, if any."""
    parent = node.parent
    while parent is not None:
        parent_id = parent.attributes.get("id") or ""
        if m := _SECTION.fullmatch(parent_id):
            return f"chapter-{m[1]}/section-{m[2]}"
        if m := _CHAPTER.fullmatch(parent_id):
            return f"chapter-{m[1]}"
        parent = parent.parent
    return None


class _Builder:
    def __init__(self) -> None:
        self.sections: list[ParsedSection] = []
        self._next_ordinal: dict[tuple[str | None, str], int] = {}

    def add(
        self,
        key: str,
        kind: SectionKind,
        label: str,
        heading: str,
        text: str,
        parent: str | None,
    ) -> None:
        ordinal = self._next_ordinal.get((parent, kind), 0)
        self._next_ordinal[(parent, kind)] = ordinal + 1
        self.sections.append(
            ParsedSection(
                key=key,
                kind=kind,
                label=label,
                heading=heading,
                text=text,
                parent_key=parent,
                ordinal=ordinal,
            )
        )


def _add_recital(b: _Builder, node: LexborNode, number: str) -> None:
    cells = node.css("td")
    if len(cells) == 2:
        b.add(f"recital-{number}", "recital", _clean(cells[0]), "", _clean(cells[1]), None)
    else:
        b.add(f"recital-{number}", "recital", f"({number})", "", "\n".join(_blocks(node)), None)


def _add_paragraph(b: _Builder, node: LexborNode, number: str, article_key: str) -> None:
    key = f"{article_key}/par-{number}"
    blocks = _blocks(node, tables=False)
    blocks = [_PAR_NUMBER.sub("", blocks[0], count=1), *blocks[1:]]
    b.add(key, "paragraph", f"{number}.", "", "\n".join(x for x in blocks if x), article_key)
    used: set[str] = set()
    for table in _children(node):
        cells = table.css("td") if table.tag == "table" else []
        if len(cells) >= 2:
            label = _clean(cells[0])
            slug = _point_slug(label, len(used) + 1, used)
            used.add(slug)
            b.add(f"{key}/pt-{slug}", "point", label, "", "\n".join(_blocks(cells[1])), key)


def _point_slug(label: str, position: int, used: set[str]) -> str:
    """Key suffix of a point: its label ("a)" -> "a"), made unique inside the paragraph.

    Bullets ("—") get their position; a repeated label (e.g. a second "a)" list in the
    same paragraph) gets a numeric suffix.
    """
    slug = label.rstrip(").")
    if not slug.isalnum():
        slug = f"n{position}"
    candidate, n = slug, 2
    while candidate in used:
        candidate, n = f"{slug}-{n}", n + 1
    return candidate


def _add_article(b: _Builder, node: LexborNode, number: str) -> None:
    key = f"art-{number}"
    paragraphs = [
        (c, m)
        for c in _children(node)
        if c.tag == "div"
        and _PARAGRAPH.fullmatch(c.attributes.get("id") or "")
        and (m := _PAR_NUMBER.match(_clean(c)))
    ]
    skip = frozenset(c.attributes["id"] for c, _ in paragraphs)
    b.add(
        key,
        "article",
        _clean(node.css_first("p.oj-ti-art")),
        _heading_of(node),
        "\n".join(_blocks(node, skip)),
        _container_of(node),
    )
    for c, m in paragraphs:
        _add_paragraph(b, c, m[1], key)


def _add_annex(b: _Builder, node: LexborNode, numeral: str) -> None:
    titles = node.css("p.oj-doc-ti")
    label = _clean(titles[0]) if titles else f"ALLEGATO {numeral}"
    heading = _clean(titles[1]) if len(titles) > 1 else ""
    b.add(f"annex-{numeral}", "annex", label, heading, "\n".join(_blocks(node)), None)


def content_fingerprint(parsed: ParsedDocument) -> str:
    """Stable sha256 of the parsed content, immune to volatile markup in the raw HTML.

    EUR-Lex pages embed monitoring scripts whose ids change on every request, so the raw
    bytes of two downloads of the same act differ; the parsed document does not.
    """
    return hashlib.sha256(parsed.model_dump_json().encode()).hexdigest()


def parse_eurlex(html: str) -> ParsedDocument:
    """Parse an EUR-Lex HTML act into a title and a flat, ordered list of sections.

    Returns no sections when the HTML has none of the expected structure.
    """
    tree = LexborHTMLParser(html)
    for marker in tree.css("a[id^='ntc']"):  # footnote reference markers, e.g. "(1)"
        marker.decompose()
    title_node = tree.css_first("div.eli-main-title")
    title = " ".join(_clean(p) for p in title_node.css("p")) if title_node else ""

    b = _Builder()
    for node in tree.css("div[id]"):
        node_id = node.attributes["id"] or ""
        if m := _RECITAL.fullmatch(node_id):
            _add_recital(b, node, m[1])
        elif m := _SECTION.fullmatch(node_id):
            label = _clean(node.css_first("p.oj-ti-section-1"))
            b.add(
                f"chapter-{m[1]}/section-{m[2]}",
                "section",
                label,
                _heading_of(node),
                "",
                f"chapter-{m[1]}",
            )
        elif m := _CHAPTER.fullmatch(node_id):
            label = _clean(node.css_first("p.oj-ti-section-1"))
            b.add(f"chapter-{m[1]}", "chapter", label, _heading_of(node), "", None)
        elif m := _ARTICLE.fullmatch(node_id):
            _add_article(b, node, m[1])
        elif m := _ANNEX.fullmatch(node_id):
            _add_annex(b, node, m[1])
    return ParsedDocument(title=title, sections=b.sections)
