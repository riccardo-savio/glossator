import pytest
from pydantic import ValidationError
from tests.fakes import HashEmbedder

from glossator.domain import Corpus
from glossator.errors import ConfigError
from glossator.strategies.base import AskRequest, get_strategy

pytestmark = pytest.mark.integration

GDPR = Corpus(id="gdpr", name="GDPR", language="it")


def test_hybrid_finds_keyword_only_match(conn, indexed_gdpr):
    # rare word only in the text: BM25 finds it even if the fake embedding doesn't help
    chunks, usage = get_strategy("hybrid").retrieve(
        conn, AskRequest(question="pseudonimizzazione", corpus_id="gdpr"), GDPR, HashEmbedder(8)
    )
    assert any("pseudonimizzazione" in c.chunk.text for c in chunks)
    assert usage.calls == 1


def test_dense_respects_top_k(conn, indexed_gdpr):
    chunks, usage = get_strategy("dense").retrieve(
        conn, AskRequest(question="consenso", corpus_id="gdpr", top_k=3), GDPR, HashEmbedder(8)
    )
    assert len(chunks) == 3
    assert usage.calls == 1


def test_hybrid_respects_top_k(conn, indexed_gdpr):
    chunks, _ = get_strategy("hybrid").retrieve(
        conn,
        AskRequest(question="trattamento dati", corpus_id="gdpr", top_k=2),
        GDPR,
        HashEmbedder(8),
    )
    assert len(chunks) <= 2


def test_unknown_strategy_raises_config_error():
    with pytest.raises(ConfigError, match="dense"):
        get_strategy("nope")


def test_ask_request_validation():
    with pytest.raises(ValidationError):
        AskRequest(question="x", corpus_id="gdpr", top_k=0)
    with pytest.raises(ValidationError):
        AskRequest(question="   ", corpus_id="gdpr")


def test_hybrid_rerank_retrieves_candidate_pool(conn, indexed_gdpr):
    from glossator.strategies.simple import RERANK_CANDIDATES

    chunks, usage = get_strategy("hybrid+rerank").retrieve(
        conn,
        AskRequest(question="trattamento dati", corpus_id="gdpr", strategy="hybrid+rerank"),
        GDPR,
        HashEmbedder(8),
    )
    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert total > 8  # more chunks than the default top_k: the extra candidates really come back
    assert len(chunks) == min(RERANK_CANDIDATES, total)
    assert len(chunks) > 8
    assert usage.calls == 1
