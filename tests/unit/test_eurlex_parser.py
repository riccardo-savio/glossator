from pathlib import Path

from glossator.parsing.eurlex import content_fingerprint, parse_eurlex

FIXTURES = Path(__file__).parent.parent / "fixtures" / "eurlex"


def read_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def by_key(name: str):
    doc = parse_eurlex(read_fixture(name))
    return doc, {s.key: s for s in doc.sections}


def test_parse_gdpr_article_6():
    doc = parse_eurlex(read_fixture("gdpr_excerpt.html"))
    s = {x.key: x for x in doc.sections}
    assert s["art-6"].kind == "article" and "Liceità del trattamento" in s["art-6"].heading
    assert s["art-6/par-1"].parent_key == "art-6"
    assert s["art-6/par-1/pt-a"].text.startswith("l'interessato ha espresso il consenso")
    assert s["recital-1"].kind == "recital"


def test_parse_gdpr_title_and_hierarchy():
    doc, s = by_key("gdpr_excerpt.html")
    assert "REGOLAMENTO (UE) 2016/679" in doc.title
    assert s["chapter-I"].label == "CAPO I" and s["chapter-I"].heading == "Disposizioni generali"
    assert s["chapter-II"].ordinal == 1
    assert s["art-1"].parent_key == "chapter-I" and s["art-1"].label == "Articolo 1"
    assert s["art-5"].parent_key == "chapter-II"
    assert [s[f"art-{n}"].ordinal for n in (5, 6, 7)] == [0, 1, 2]
    assert s["art-6/par-1/pt-b"].ordinal == 1 and s["art-6/par-1/pt-b"].label == "b)"
    assert s["art-6/par-2"].ordinal == 1 and s["art-6/par-2"].label == "2."


def test_article_text_excludes_child_paragraphs():
    _, s = by_key("gdpr_excerpt.html")
    assert s["art-6"].text == ""
    assert s["art-6/par-1"].text == (
        "Il trattamento è lecito solo se e nella misura in cui ricorre "
        "almeno una delle seguenti condizioni:\n"
        "La lettera f) del primo comma non si applica al trattamento di dati effettuato "
        "dalle autorità pubbliche nell'esecuzione dei loro compiti."
    )
    assert "consenso" not in s["art-6/par-1"].text


def test_article_4_definitions_stay_searchable():
    _, s = by_key("gdpr_excerpt.html")
    assert "pseudonimizzazione" in s["art-4"].text
    assert "\xa0" not in s["art-4"].text and "  " not in s["art-4"].text


def test_recitals_and_footnote_markers():
    _, s = by_key("gdpr_excerpt.html")
    recitals = [x for x in s.values() if x.kind == "recital"]
    assert [x.key for x in recitals] == ["recital-1", "recital-2", "recital-3"]
    assert s["recital-1"].label == "(1)" and s["recital-1"].parent_key is None
    assert s["recital-1"].text.startswith("La protezione delle persone fisiche")


def test_parse_aiact_annex():
    doc = parse_eurlex(read_fixture("aiact_excerpt.html"))
    assert any(x.key == "annex-III" and x.kind == "annex" for x in doc.sections)


def test_aiact_annex_and_section_nesting():
    _, s = by_key("aiact_excerpt.html")
    annex = s["annex-III"]
    assert annex.label == "ALLEGATO III" and annex.parent_key is None
    assert annex.heading.startswith("Sistemi di IA ad alto rischio")
    assert "identificazione biometrica remota" in annex.text
    assert s["chapter-III/section-1"].parent_key == "chapter-III"
    assert s["chapter-III/section-1"].label == "SEZIONE 1"
    assert s["art-6"].parent_key == "chapter-III/section-1"


def test_sections_are_unique_and_parents_exist():
    for name in ("gdpr_excerpt.html", "aiact_excerpt.html"):
        doc = parse_eurlex(read_fixture(name))
        keys = [x.key for x in doc.sections]
        assert len(keys) == len(set(keys))
        assert all(x.parent_key is None or x.parent_key in keys for x in doc.sections)


def test_html_without_structure_yields_no_sections():
    doc = parse_eurlex("<html><body>Please enable JavaScript</body></html>")
    assert doc.sections == []


def _paragraph_html(rows: list[str]) -> str:
    table = (
        '<table><tbody><tr><td><p class="oj-normal">{}</p></td>'
        '<td><p class="oj-normal">testo {}</p></td></tr></tbody></table>'
    )
    body = "".join(table.format(label, i) for i, label in enumerate(rows))
    return (
        '<div id="art_9"><p class="oj-ti-art">Articolo 9</p>'
        '<div class="eli-title" id="art_9.tit_1"><p class="oj-sti-art">T</p></div>'
        f'<div id="009.001"><p class="oj-normal">1.   Intro:</p>{body}</div></div>'
    )


def test_point_keys_stay_unique_for_bullets_and_repeated_labels():
    doc = parse_eurlex(_paragraph_html(["—", "—", "a)", "a)"]))
    points = [x.key for x in doc.sections if x.kind == "point"]
    assert points == [
        "art-9/par-1/pt-n1",
        "art-9/par-1/pt-n2",
        "art-9/par-1/pt-a",
        "art-9/par-1/pt-a-2",
    ]


def _with_monitoring_script(html: str, agent_id: str, rpid: str) -> str:
    script = (
        '<script type="text/javascript" src="/js/ruxit.js" '
        f'data-dtconfig="app=1|agentId={agent_id}|rpid={rpid}|cuc=x"></script>'
    )
    assert "<body" in html
    return html.replace("<body", script + "<body", 1)


def test_fingerprint_ignores_monitoring_script_ids():
    base = read_fixture("gdpr_excerpt.html")
    a = _with_monitoring_script(base, "AAA111", "111")
    b = _with_monitoring_script(base, "BBB222", "222")
    assert a != b
    assert content_fingerprint(parse_eurlex(a)) == content_fingerprint(parse_eurlex(b))


def test_fingerprint_changes_with_article_text():
    base = read_fixture("gdpr_excerpt.html")
    changed = base.replace("Liceità del trattamento", "Liceità zibaldone")
    assert changed != base
    assert content_fingerprint(parse_eurlex(changed)) != content_fingerprint(parse_eurlex(base))
