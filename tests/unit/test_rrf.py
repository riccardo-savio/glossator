from glossator.domain import Chunk, ScoredChunk, chunk_id, document_id, section_id
from glossator.store.search import rrf_fuse

DOC = document_id("c", "s")


def sc(name: str, score: float = 0.0) -> ScoredChunk:
    sid = section_id(DOC, name)
    return ScoredChunk(
        chunk=Chunk(
            id=chunk_id(sid, "plain", 0),
            section_id=sid,
            document_id=DOC,
            corpus_id="c",
            profile="plain",
            ordinal=0,
            heading=name,
            text=name,
        ),
        score=score,
    )


def test_rrf_prefers_items_in_both_lists():
    a, b, c = sc("a"), sc("b"), sc("c")
    fused = rrf_fuse([[a, b], [c, a]], k=3)
    assert fused[0].chunk.id == a.chunk.id and len(fused) == 3


def test_rrf_truncates_and_scores_by_rank():
    a, b, c = sc("a"), sc("b"), sc("c")
    fused = rrf_fuse([[a, b, c]], k=2, rrf_k=60)
    assert [f.chunk.id for f in fused] == [a.chunk.id, b.chunk.id]
    assert fused[0].score == 1 / 61 and fused[1].score == 1 / 62


def test_rrf_empty():
    assert rrf_fuse([], k=3) == []
