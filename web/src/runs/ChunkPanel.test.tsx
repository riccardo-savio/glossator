import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as client from "../api/client";
import { chunk } from "../test/fixtures";
import { ChunkPanel } from "./ChunkPanel";

afterEach(() => vi.restoreAllMocks());

describe("ChunkPanel", () => {
  it("scrolls into view and takes focus when the chunk changes", async () => {
    const scroll = vi.fn();
    Element.prototype.scrollIntoView = scroll;
    vi.spyOn(client, "getChunk").mockResolvedValue(chunk());
    const { rerender } = render(<ChunkPanel chunkId="a" heading="A" onClose={vi.fn()} />);
    const panel = screen.getByRole("complementary", { name: "Chunk" });
    expect(scroll).toHaveBeenCalledTimes(1);
    expect(scroll).toHaveBeenCalledWith({ block: "nearest" });
    expect(panel).toHaveFocus();
    await screen.findByRole("heading", { name: chunk().heading });

    screen.getByRole("button", { name: "Close" }).focus();
    rerender(<ChunkPanel chunkId="b" heading="B" onClose={vi.fn()} />);
    expect(scroll).toHaveBeenCalledTimes(2);
    expect(panel).toHaveFocus();
    await screen.findByRole("heading", { name: chunk().heading });
  });

  it("shows text and context", async () => {
    const c = chunk();
    const spy = vi.spyOn(client, "getChunk").mockResolvedValue(c);
    const { rerender } = render(<ChunkPanel chunkId={c.id} heading="saved" onClose={vi.fn()} />);
    expect(screen.getByText("Loading…")).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: c.heading })).toBeInTheDocument();
    expect(document.querySelector(".chunk-text")!.textContent).toBe(c.text);
    expect(screen.queryByText("Context")).not.toBeInTheDocument();
    expect(spy).toHaveBeenCalledWith(c.id);

    spy.mockResolvedValue({ ...c, id: "other", context: "surrounding text" });
    rerender(<ChunkPanel chunkId="other" heading="saved" onClose={vi.fn()} />);
    expect(await screen.findByText("surrounding text")).toBeInTheDocument();
  });

  it("says the chunk is gone on 404 and keeps the heading", async () => {
    vi.spyOn(client, "getChunk").mockRejectedValue(new client.ApiError(404, "not found"));
    render(<ChunkPanel chunkId="x" heading="Art. 6" onClose={vi.fn()} />);
    expect(await screen.findByText("This chunk is no longer in the corpus.")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Art. 6" })).toBeInTheDocument();
  });

  it("shows the message on other errors", async () => {
    vi.spyOn(client, "getChunk").mockRejectedValue(new client.ApiError(500, "boom"));
    render(<ChunkPanel chunkId="x" heading="Art. 6" onClose={vi.fn()} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("boom");
  });
});
