import type { OpenChunk } from "./labels";

export interface ChunkRef {
  chunk_id: string;
  heading: string;
  score: number;
}

export function isChunkRef(v: unknown): v is ChunkRef {
  if (typeof v !== "object" || v === null) return false;
  const c = v as Record<string, unknown>;
  return (
    typeof c.chunk_id === "string" && typeof c.heading === "string" && typeof c.score === "number"
  );
}

export function ChunkList({ chunks, onOpenChunk }: { chunks: ChunkRef[]; onOpenChunk: OpenChunk }) {
  return (
    <ul className="chunk-list">
      {chunks.map((c, i) => (
        <li key={`${c.chunk_id}-${i}`}>
          <button type="button" onClick={() => onOpenChunk(c.chunk_id, c.heading)}>
            <span className="chunk-heading">{c.heading}</span>{" "}
            <span className="chunk-score">{c.score.toFixed(3)}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}
