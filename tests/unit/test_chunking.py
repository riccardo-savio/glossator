import uuid
from pathlib import Path

import pytest

from glossator.chunking import chunk_sections, count_tokens
from glossator.domain import (
    ParsedDocument,
    Section,
    build_sections,
    document_id,
    section_id,
)
from glossator.parsing.eurlex import parse_eurlex

FIXTURES = Path(__file__).parent.parent / "fixtures" / "eurlex"


def make_section(key, kind, text, *, label="", heading="", parent=None, ordinal=0):
    doc = uuid.UUID(int=1)
    return Section(
        id=section_id(doc, key),
        document_id=doc,
        parent_id=section_id(doc, parent) if parent else None,
        key=key,
        kind=kind,
        label=label,
        heading=heading,
        text=text,
        ordinal=ordinal,
    )


def long_paragraph_section(tokens: int) -> Section:
    sentences, i = [], 0
    while count_tokens(" ".join(sentences)) < tokens:
        sentences.append(
            f"Il titolare del trattamento adotta la misura numero {i} entro il termine previsto."
        )
        i += 1
    return make_section("art-1/par-1", "paragraph", " ".join(sentences), label="1.")


def test_points_are_merged_into_paragraph_chunk(gdpr_sections):
    chunks = chunk_sections(gdpr_sections, "gdpr", "GDPR", "plain")
    par = next(
        c for c in chunks if c.heading.endswith("Articolo 6 (Liceità del trattamento), paragrafo 1")
    )
    assert "l'interessato ha espresso il consenso" in par.text
    assert "\na) l'interessato ha espresso" in par.text
    assert par.heading == "GDPR — Articolo 6 (Liceità del trattamento), paragrafo 1"
    assert par.corpus_id == "gdpr" and par.profile == "plain" and par.context is None
    # points do not produce chunks of their own
    assert not any(c.text.startswith("a) ") for c in chunks)


def test_long_text_is_split_under_budget():
    chunks = chunk_sections(
        [long_paragraph_section(tokens=1500)], "c", "T", "plain", max_tokens=512
    )
    assert len(chunks) >= 3 and all(count_tokens(c.text) <= 512 for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)
    assert len({c.section_id for c in chunks}) == 1 and len({c.heading for c in chunks}) == 1


def test_sentence_longer_than_budget_is_split_on_whitespace():
    sec = make_section("annex-I", "annex", "parola " * 1000, label="ALLEGATO I", heading="X")
    chunks = chunk_sections([sec], "c", "T", "plain", max_tokens=100)
    assert len(chunks) > 1 and all(count_tokens(c.text) <= 100 for c in chunks)


def test_headings_and_article_rules(gdpr_sections):
    chunks = chunk_sections(gdpr_sections, "gdpr", "GDPR", "plain")
    headings = [c.heading for c in chunks]
    assert "GDPR — Considerando 1" in headings
    assert any(h.startswith("GDPR — Articolo 4 (Definizioni)") for h in headings)
    # chapters/sections never produce chunks
    assert not any("CAPO" in h for h in headings)


def test_article_intro_and_annex_heading():
    secs = [
        make_section("art-5", "article", "Intro.", label="Articolo 5", heading="Principi"),
        make_section("art-5/par-1", "paragraph", "Testo.", label="1.", parent="art-5", ordinal=1),
        make_section("annex-III", "annex", "Blocco.", label="ALLEGATO III", heading="Alto rischio"),
    ]
    chunks = chunk_sections(secs, "ai", "AI Act", "plain")
    assert [c.heading for c in chunks] == [
        "AI Act — Articolo 5 (Principi)",
        "AI Act — Articolo 5 (Principi), paragrafo 1",
        "AI Act — Allegato III (Alto rischio)",
    ]
    assert chunks[0].section_id == secs[0].id and chunks[1].section_id == secs[1].id


@pytest.mark.parametrize("name,title", [("gdpr", "GDPR"), ("aiact", "AI Act")])
def test_all_fixture_chunks_within_budget(name, title):
    doc = document_id(name, f"file:{name}")
    parsed: ParsedDocument = parse_eurlex((FIXTURES / f"{name}_excerpt.html").read_text())
    chunks = chunk_sections(build_sections(doc, parsed), name, title, "plain")
    sizes = [count_tokens(c.text) for c in chunks]
    assert chunks and all(0 < s <= 512 for s in sizes)
    assert all(c.text.strip() for c in chunks)
    keys = [(c.section_id, c.ordinal) for c in chunks]
    assert len(set(keys)) == len(keys)


def test_nested_points_keep_document_order():
    # Ordinals are per (parent, kind), so b.i (0) must not sort ahead of b (1).
    secs = [
        make_section("art-1/par-1", "paragraph", "Testo:", label="1."),
        make_section("art-1/par-1/pt-a", "point", "uno", label="a)", parent="art-1/par-1"),
        make_section(
            "art-1/par-1/pt-b", "point", "due", label="b)", parent="art-1/par-1", ordinal=1
        ),
        make_section(
            "art-1/par-1/pt-b/pt-i", "point", "due-i", label="i)", parent="art-1/par-1/pt-b"
        ),
        make_section(
            "art-1/par-1/pt-c", "point", "tre", label="c)", parent="art-1/par-1", ordinal=2
        ),
    ]
    (chunk,) = chunk_sections(secs, "c", "T", "plain")
    assert chunk.text.split("\n") == ["Testo:", "a) uno", "b) due", "i) due-i", "c) tre"]


def test_passage_is_an_owner_with_its_title_as_heading():
    sec = make_section("passage-1", "passage", "Paris is a city.", label="Paris", heading="Paris")
    [chunk] = chunk_sections([sec], "hotpot", "HotpotQA", "plain")
    assert chunk.heading == "Paris" and chunk.text == "Paris is a city."
