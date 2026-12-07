from glossator.domain import Chunk, ScoredChunk
from glossator.workflows.agentic import FINALIZE_MAX_CHUNKS, finalize_context


def _seen(n: int) -> dict[str, ScoredChunk]:
    out = {}
    for i in range(n):
        chunk = Chunk.model_construct(id=f"c{i}", heading="h", text="t")
        out[f"c{i}"] = ScoredChunk(chunk=chunk, score=1.0)
    return out


def test_finalize_context_keeps_the_first_chunks_in_order():
    picked = finalize_context(_seen(FINALIZE_MAX_CHUNKS + 5))
    assert [str(sc.chunk.id) for sc in picked] == [f"c{i}" for i in range(FINALIZE_MAX_CHUNKS)]


def test_finalize_context_keeps_everything_below_the_cap():
    assert len(finalize_context(_seen(3))) == 3
