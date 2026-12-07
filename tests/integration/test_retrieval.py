import pytest
from tests.fakes import HashEmbedder

from glossator.domain import Corpus
from glossator.retrieval import search_chunks
from glossator.store.repository import list_corpora
from glossator.strategies.base import AskRequest, get_strategy

pytestmark = pytest.mark.integration

GDPR = Corpus(id="gdpr", name="GDPR", language="it")


def test_keyword_mode_does_not_embed(conn, indexed_gdpr):
    chunks, usage = search_chunks(
        conn, GDPR, "plain", "pseudonimizzazione", "keyword", 5, HashEmbedder(8)
    )
    assert chunks and usage.calls == 0


def test_dense_mode_embeds(conn, indexed_gdpr):
    chunks, usage = search_chunks(conn, GDPR, "plain", "consenso", "dense", 3, HashEmbedder(8))
    assert len(chunks) == 3 and usage.calls == 1


def test_hybrid_mode_matches_hybrid_strategy(conn, indexed_gdpr):
    req = AskRequest(question="liceità del trattamento", corpus_id="gdpr", top_k=5)
    via_strategy, _ = get_strategy("hybrid").retrieve(conn, req, GDPR, HashEmbedder(8))
    direct, _ = search_chunks(conn, GDPR, "plain", req.question, "hybrid", 5, HashEmbedder(8))
    assert [c.chunk.id for c in direct] == [c.chunk.id for c in via_strategy]


def test_list_corpora_sorted(conn, two_corpora_indexed):
    assert [c.id for c in list_corpora(conn)] == ["gdpr", "other"]
