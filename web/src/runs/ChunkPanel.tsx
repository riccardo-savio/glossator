import { useEffect, useRef, useState } from "react";
import { ApiError, getChunk } from "../api/client";
import type { ChunkOut } from "../api/types";

type Loaded = { kind: "ok"; chunk: ChunkOut } | { kind: "gone" } | { kind: "error"; message: string };

// Tagged with the chunk it answers, so a stale result reads as "loading" for a new id.
type Settled = Loaded & { chunkId: string };

export function ChunkPanel({
  chunkId,
  heading,
  onClose,
}: {
  chunkId: string;
  heading: string;
  onClose: () => void;
}) {
  const [settled, setSettled] = useState<Settled | null>(null);
  const state = settled?.chunkId === chunkId ? settled : null;
  const panel = useRef<HTMLElement>(null);

  // The panel renders at the bottom of the run: bring it to the user.
  useEffect(() => {
    panel.current?.scrollIntoView({ block: "nearest" });
    panel.current?.focus({ preventScroll: true });
  }, [chunkId]);

  useEffect(() => {
    let cancelled = false;
    getChunk(chunkId).then(
      (chunk) => {
        if (!cancelled) setSettled({ chunkId, kind: "ok", chunk });
      },
      (e: unknown) => {
        if (cancelled) return;
        if (e instanceof ApiError && e.status === 404) setSettled({ chunkId, kind: "gone" });
        else {
          const message = e instanceof Error ? e.message : String(e);
          setSettled({ chunkId, kind: "error", message });
        }
      },
    );
    return () => {
      cancelled = true;
    };
  }, [chunkId]);

  return (
    <aside className="chunk-panel" aria-label="Chunk" tabIndex={-1} ref={panel}>
      <button type="button" onClick={onClose}>
        Close
      </button>
      {state === null && <p>Loading…</p>}
      {state?.kind === "ok" && (
        <>
          <h3>{state.chunk.heading}</h3>
          <p className="chunk-text">{state.chunk.text}</p>
          {state.chunk.context !== null && (
            <>
              <h4>Context</h4>
              <p className="chunk-context">{state.chunk.context}</p>
            </>
          )}
        </>
      )}
      {state?.kind === "gone" && (
        <>
          <h3>{heading}</h3>
          <p>This chunk is no longer in the corpus.</p>
        </>
      )}
      {state?.kind === "error" && (
        <>
          <h3>{heading}</h3>
          <p role="alert">{state.message}</p>
        </>
      )}
    </aside>
  );
}
