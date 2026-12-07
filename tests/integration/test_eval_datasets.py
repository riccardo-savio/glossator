import json

import pytest
from tests.fakes import CitingChat

from glossator.domain import section_id
from glossator.errors import ConfigError, NotFoundError
from glossator.eval.datasets import EvalDataset, EvalItem, validate_dataset
from glossator.eval.draft import draft_questions
from glossator.store.repository import corpus_profile_incomplete, get_corpus
from glossator.store.sections import articles_with_references, section_keys, section_text_tree

pytestmark = pytest.mark.integration


def ds(*items: EvalItem) -> EvalDataset:
    return EvalDataset(name="x", kind="judged", items=list(items))


def it(id_: str, keys: list[str], corpus: str = "gdpr") -> EvalItem:
    return EvalItem(
        id=id_, corpus_id=corpus, question="?", reference_answer="r", gold_section_keys=keys
    )


@pytest.fixture
def linked(conn, indexed_gdpr):
    """Resolved cross-article references (the excerpt's own ones point outside it)."""
    for src, dst in [("art-6/par-4", "art-7"), ("art-2", "art-6/par-1"), ("art-6", "art-6/par-2")]:
        conn.execute(
            "INSERT INTO section_refs (src_section_id, raw, target_key, dst_section_id)"
            " VALUES (%s, 'articolo', %s, %s)",
            (section_id(indexed_gdpr, src), dst, section_id(indexed_gdpr, dst)),
        )


def test_section_keys(conn, indexed_gdpr):
    keys = section_keys(conn, "gdpr")
    assert {"art-6", "art-6/par-1", "recital-1"} <= keys


def test_section_text_tree_walks_descendants_in_order(conn, indexed_gdpr):
    text = section_text_tree(conn, section_id(indexed_gdpr, "art-6"))
    assert text.startswith("Articolo 6")
    par = [section_id(indexed_gdpr, f"art-6/par-{i}") for i in (1, 4)]
    first, last = (
        conn.execute("SELECT text FROM sections WHERE id = %s", (p,)).fetchone()[0] for p in par
    )
    assert 0 < text.index(first) < text.index(last)
    assert "Articolo 7" not in text


def test_articles_with_references_are_resolved_article_pairs(conn, linked):
    pairs = articles_with_references(conn, "gdpr")
    assert [(a.key, b.key) for a, b in pairs] == [("art-2", "art-6"), ("art-6", "art-7")]
    assert all(a.kind == "article" and b.kind == "article" and a.id != b.id for a, b in pairs)
    assert pairs == sorted(pairs, key=lambda p: (p[0].key, p[1].key))
    assert len({(a.key, b.key) for a, b in pairs}) == len(pairs)


def test_validate_dataset_accepts_hierarchical_gold(conn, indexed_gdpr):
    validate_dataset(conn, ds(it("q1", ["art-6", "art-7"])))


def test_validate_dataset_names_missing_keys(conn, indexed_gdpr):
    with pytest.raises(ConfigError, match="q1: art-99"):
        validate_dataset(conn, ds(it("q1", ["art-99"])))


def test_validate_dataset_limits_missing_pairs_to_five(conn, indexed_gdpr):
    items = [it(f"q{i}", ["art-99"]) for i in range(8)]
    with pytest.raises(ConfigError) as exc:
        validate_dataset(conn, ds(*items))
    assert "q4: art-99" in str(exc.value) and "q5: art-99" not in str(exc.value)


def test_validate_dataset_unknown_corpus(conn, indexed_gdpr):
    with pytest.raises(NotFoundError):
        validate_dataset(conn, ds(it("q1", ["art-6"], corpus="nope")))


def test_draft_mixes_reference_and_single_questions(conn, linked):
    items = draft_questions(conn, CitingChat(), get_corpus(conn, "gdpr"), n=4, seed=1)
    assert len(items) == 4 and {i.id for i in items} == {f"gdpr-{k:03d}" for k in range(4)}
    assert any("reference" in i.tags and len(i.gold_section_keys) == 2 for i in items)
    assert any(i.tags == ["single"] and len(i.gold_section_keys) == 1 for i in items)
    assert all(i.question == "fake question?" for i in items)
    validate_dataset(conn, ds(*items))


def test_draft_completes_with_single_articles_when_pairs_run_out(conn, indexed_gdpr):
    items = draft_questions(conn, CitingChat(), get_corpus(conn, "gdpr"), n=3)
    assert len(items) == 3 and all(i.tags == ["single"] for i in items)


def test_draft_is_deterministic(conn, indexed_gdpr):
    corpus = get_corpus(conn, "gdpr")
    a = draft_questions(conn, CitingChat(), corpus, n=3, seed=5)
    b = draft_questions(conn, CitingChat(), corpus, n=3, seed=5)
    assert [i.gold_section_keys for i in a] == [i.gold_section_keys for i in b]


def test_draft_json_roundtrip(conn, indexed_gdpr):
    items = draft_questions(conn, CitingChat(), get_corpus(conn, "gdpr"), n=2)
    assert [EvalItem.model_validate(json.loads(i.model_dump_json())) for i in items] == items


def test_corpus_profile_incomplete_counts_unembedded_and_uncontexted(conn, indexed_gdpr):
    assert corpus_profile_incomplete(conn, "gdpr", "plain") == 0
    conn.execute("UPDATE chunks SET embedding = NULL WHERE id = (SELECT id FROM chunks LIMIT 1)")
    assert corpus_profile_incomplete(conn, "gdpr", "plain") == 1
    # a plain chunk has no context by design: only contextual chunks need one
    conn.execute("UPDATE chunks SET embedding = '[1,0,0,0,0,0,0,0]' WHERE embedding IS NULL")
    assert corpus_profile_incomplete(conn, "gdpr", "plain") == 0
    conn.execute("UPDATE chunks SET profile = 'contextual'")
    assert corpus_profile_incomplete(conn, "gdpr", "contextual") > 0
    conn.execute("UPDATE chunks SET context = 'c'")
    assert corpus_profile_incomplete(conn, "gdpr", "contextual") == 0


def test_validate_hotpotqa_requires_the_source_document(conn, indexed_gdpr):
    dataset = EvalDataset(name="hotpotqa:3", kind="benchmark", items=[it("q1", ["art-6"])])
    with pytest.raises(ConfigError, match="glossator ingest gdpr hotpotqa:3"):
        validate_dataset(conn, dataset)
    conn.execute("UPDATE documents SET source = 'hotpotqa:3'")
    validate_dataset(conn, dataset)
