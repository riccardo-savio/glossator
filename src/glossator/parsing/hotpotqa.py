"""Parse HotpotQA rows (JSONL) into one document of Wikipedia passages."""

import hashlib
import json

from glossator.domain import ParsedDocument, ParsedSection
from glossator.errors import SourceError


def passage_key(title: str) -> str:
    """Stable section key of the passage with this Wikipedia title."""
    return "passage-" + hashlib.sha1(title.encode()).hexdigest()[:12]


def parse_hotpotqa(raw: str) -> ParsedDocument:
    """One ``passage`` section per distinct title, in order of first appearance."""
    passages: dict[str, str] = {}
    questions = 0
    for number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            context = json.loads(line)["context"]
            pairs = list(zip(context["title"], context["sentences"], strict=True))
            texts = [(title, "".join(sentences).strip()) for title, sentences in pairs]
        except (ValueError, KeyError, TypeError) as exc:
            raise SourceError(f"HotpotQA line {number} is not a valid row: {exc!r}") from exc
        questions += 1
        for title, text in texts:
            passages.setdefault(title, text)
    sections = [
        ParsedSection(
            key=passage_key(title),
            kind="passage",
            label=title,
            heading=title,
            text=text,
            parent_key=None,
            ordinal=i,
        )
        for i, (title, text) in enumerate(passages.items())
    ]
    return ParsedDocument(
        title=f"HotpotQA distractor validation ({questions} questions)", sections=sections
    )
