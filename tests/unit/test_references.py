from pathlib import Path

import pytest

from glossator.parsing.eurlex import parse_eurlex
from glossator.parsing.references import extract_refs

FIXTURES = Path(__file__).parent.parent / "fixtures" / "eurlex"

# Hand-annotated synthetic cases: (text, current_article, [(target_key, external), ...]).
CASES = [
    ("ai sensi dell'articolo 6, paragrafo 1, lettera a)", None, [("art-6/par-1/pt-a", False)]),
    ("di cui agli articoli 13 e 14", None, [("art-13", False), ("art-14", False)]),
    ("conformemente al paragrafo 4", "art-6", [("art-6/par-4", False)]),
    ("elencati nell'allegato III", None, [("annex-III", False)]),
    ("cfr. considerando 47", None, [("recital-47", False)]),
    ("articolo 3 del regolamento (UE) 2019/1020", None, [(None, True)]),
    ("il presente regolamento si applica", None, []),
    ("allegato III, punto 1", None, [("annex-III", False)]),
    ("agli articoli da 13 a 15", None, [("art-13", False), ("art-14", False), ("art-15", False)]),
    ("dei considerando 3 e 4", None, [("recital-3", False), ("recital-4", False)]),
    ("allegati I e II", None, [("annex-I", False), ("annex-II", False)]),
    ("Articolo 5", None, [("art-5", False)]),
    # relative reference without any current article cannot be resolved: ignored
    ("conformemente al paragrafo 4", None, []),
    # explicit article wins over the current one
    ("il paragrafo 1 dell'articolo 5", "art-6", [("art-5/par-1", False)]),
    # letters with sub-labels are out of scope: degrade to the paragraph
    ("l'articolo 6, paragrafo 1, lettera a bis)", None, [("art-6/par-1", False)]),
    # duplicates collapse, first occurrence wins
    ("l'articolo 6 e ancora l'articolo 6", None, [("art-6", False)]),
    ("articolo 5 e articolo 6, poi articolo 5", None, [("art-5", False), ("art-6", False)]),
    # a paragraph of an external act is not an internal ref
    ("il paragrafo 1 della direttiva 95/46/CE", "art-6", [(None, True)]),
    (
        "il paragrafo 1 dell'articolo 5 della direttiva (UE) 2016/680",
        "art-6",
        [(None, True)],
    ),
    # dates and act numbers are not list items
    ("articolo 5, 12 aprile 2016", None, [("art-5", False)]),
    ("articolo 6 e 2016/679", None, [("art-6", False)]),
    # bare letters have no paragraph to attach to
    ("di cui alle lettere a) e b)", "art-6", []),
]

# Cases taken verbatim from section texts of the real fixtures:
# (fixture, snippet, section key, expected). The current article is derived from the key.
REAL_CASES = [
    (
        "gdpr_excerpt.html",
        "L'articolo 8, paragrafo 1, della Carta dei diritti fondamentali dell'Unione europea "
        "(«Carta») e l'articolo 16, paragrafo 1, del trattato sul funzionamento dell'Unione "
        "europea («TFUE»)",
        "recital-1",
        [(None, True), (None, True)],
    ),
    (
        "gdpr_excerpt.html",
        "La direttiva 95/46/CE del Parlamento europeo e del Consiglio",
        "recital-3",
        [(None, True)],
    ),
    (
        "gdpr_excerpt.html",
        "di cui agli articoli da 12 a 15 della medesima direttiva",
        "art-2/par-4",
        [(None, True)],
    ),
    (
        "gdpr_excerpt.html",
        "conformemente all'articolo 98",
        "art-2/par-3",
        [("art-98", False)],
    ),
    (
        "gdpr_excerpt.html",
        "il servizio definito all'articolo 1, paragrafo 1, lettera b), della direttiva (UE) "
        "2015/1535 del Parlamento europeo e del Consiglio",
        "art-4",
        [(None, True)],
    ),
    (
        "gdpr_excerpt.html",
        "in conformità del paragrafo 1, lettere c) ed e)",
        "art-6/par-2",
        [("art-6/par-1/pt-c", False), ("art-6/par-1/pt-e", False)],
    ),
    (
        "gdpr_excerpt.html",
        "il rispetto del paragrafo 1 e in grado di comprovarlo",
        "art-5/par-2",
        [("art-5/par-1", False)],
    ),
    (
        "gdpr_excerpt.html",
        "ai sensi dell'articolo 9, oppure se siano trattati dati relativi a condanne penali e "
        "a reati ai sensi dell'articolo 10",
        "art-6/par-4/pt-c",
        [("art-9", False), ("art-10", False)],
    ),
    (
        "aiact_excerpt.html",
        "fatti salvi l'articolo 10, paragrafo 5, e l'articolo 59 del presente regolamento",
        "art-2/par-7",
        [("art-10/par-5", False), ("art-59", False)],
    ),
    (
        "aiact_excerpt.html",
        "ai sensi dell'articolo 6, paragrafo 1, relativo a prodotti disciplinati dalla normativa "
        "di armonizzazione dell'Unione elencata nell'allegato I, sezione B",
        "art-2/par-2",
        [("art-6/par-1", False), ("annex-I", False)],
    ),
    (
        "aiact_excerpt.html",
        "ricorso all'articolo 16 TFUE",
        "recital-3",
        [(None, True)],
    ),
    (
        "aiact_excerpt.html",
        "di cui al capo II del regolamento (UE) 2022/2065",
        "art-2/par-5",
        [(None, True)],
    ),
    (
        "aiact_excerpt.html",
        "modificare il paragrafo 3, secondo comma, del presente articolo",
        "art-6/par-6",
        [("art-6/par-3", False)],
    ),
    (
        "aiact_excerpt.html",
        "adottate in conformità dei paragrafi 6 e 7 del presente articolo",
        "art-6/par-8",
        [("art-6/par-6", False), ("art-6/par-7", False)],
    ),
    (
        "aiact_excerpt.html",
        "a norma della lettera a) è il sistema di IA",
        "art-6/par-1/pt-b",
        [],
    ),
    (
        "aiact_excerpt.html",
        "sistemi di IA ad alto rischio a norma dell'articolo 6, paragrafo 2, sono i sistemi",
        "annex-III",
        [("art-6/par-2", False)],
    ),
    (
        "aiact_excerpt.html",
        "Oltre ai sistemi di IA ad alto rischio di cui al paragrafo 1, sono considerati ad alto "
        "rischio anche i sistemi di IA di cui all'allegato III",
        "art-6/par-2",
        [("art-6/par-1", False), ("annex-III", False)],
    ),
]


def _section_texts(name: str) -> dict[str, str]:
    doc = parse_eurlex((FIXTURES / name).read_text(encoding="utf-8"))
    return {s.key: s.text for s in doc.sections}


def _article_of(key: str) -> str | None:
    return key.split("/")[0] if key.startswith("art-") else None


def _norm(text: str) -> str:
    return text.replace("’", "'")


@pytest.mark.parametrize("text,current,expected", CASES)
def test_extract_refs(text, current, expected):
    got = [(r.target_key, r.external) for r in extract_refs(text, current)]
    assert got == expected


@pytest.mark.parametrize("fixture,snippet,key,expected", REAL_CASES)
def test_extract_refs_real_fixture_cases(fixture, snippet, key, expected):
    assert snippet in _norm(_section_texts(fixture)[key]), "snippet must come from the fixture"
    got = [(r.target_key, r.external) for r in extract_refs(snippet, _article_of(key))]
    assert got == expected


def test_raw_is_verbatim_span():
    text = "ai sensi dell'articolo 6, paragrafo 1, lettera a), si applica"
    (ref,) = extract_refs(text, None)
    assert ref.raw == "articolo 6, paragrafo 1, lettera a)"
    assert ref.raw in text


def test_multiple_targets_share_the_whole_span_as_raw():
    refs = extract_refs("di cui agli articoli 13 e 14", None)
    assert [r.raw for r in refs] == ["articoli 13 e 14", "articoli 13 e 14"]


def test_order_of_appearance():
    refs = extract_refs("allegato III, poi considerando 5 e infine articolo 2", None)
    assert [r.target_key for r in refs] == ["annex-III", "recital-5", "art-2"]


@pytest.mark.parametrize("fixture", ["gdpr_excerpt.html", "aiact_excerpt.html"])
def test_extract_refs_on_every_fixture_section(fixture):
    total = 0
    for key, text in _section_texts(fixture).items():
        refs = extract_refs(text, _article_of(key))
        idents = [(r.target_key, r.external, r.raw if r.target_key is None else "") for r in refs]
        assert len(set(idents)) == len(idents)
        total += len(refs)
    assert total > 0
