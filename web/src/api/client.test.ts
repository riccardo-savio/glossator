import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  getChunk,
  getRun,
  listCorpora,
  listRuns,
  runEventsUrl,
  startAsk,
} from "./client";
import type { AskRequest } from "./types";

function mockFetch(status: number, body: unknown) {
  const fn = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(body), { status }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("client", () => {
  it("lists runs without eval runs", async () => {
    const fetchMock = mockFetch(200, []);
    await listRuns({ limit: 50, excludeEval: true });
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/runs?limit=50&exclude_eval=true");
  });

  it("passes the abort signal to fetch", async () => {
    const fetchMock = mockFetch(200, {});
    const ctrl = new AbortController();
    await getRun("r1", ctrl.signal);
    expect(fetchMock.mock.calls[0]?.[1]?.signal).toBe(ctrl.signal);
  });

  it("lists corpora", async () => {
    const fetchMock = mockFetch(200, [{ id: "gdpr" }]);
    expect(await listCorpora()).toEqual([{ id: "gdpr" }]);
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/corpora");
  });

  it("encodes run ids with colons", async () => {
    const fetchMock = mockFetch(200, {});
    await getRun("e:q1:auto:plain");
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/runs/e%3Aq1%3Aauto%3Aplain");
  });

  it("encodes chunk ids and event urls", async () => {
    const fetchMock = mockFetch(200, {});
    await getChunk("a/b c");
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/chunks/a%2Fb%20c");
    expect(runEventsUrl("e:1")).toBe("/runs/e%3A1/events");
  });

  it("turns a 404 detail into ApiError", async () => {
    mockFetch(404, { detail: "chunk not found: x" });
    const err = await getChunk("x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(404);
    expect((err as ApiError).message).toBe("chunk not found: x");
  });

  it("joins 422 validation messages", async () => {
    mockFetch(422, { detail: [{ msg: "a" }, { msg: "b" }] });
    const err = await getRun("x").catch((e: unknown) => e);
    expect((err as ApiError).status).toBe(422);
    expect((err as ApiError).message).toBe("a; b");
  });

  it("falls back to the status when there is no usable detail", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("<html>boom</html>", { status: 502 })),
    );
    const err = await getRun("x").catch((e: unknown) => e);
    expect((err as ApiError).message).toBe("HTTP 502");
  });

  it("posts the ask body as JSON", async () => {
    const fetchMock = mockFetch(202, { run_id: "r1" });
    const req: AskRequest = {
      question: "q?",
      corpus_id: "gdpr",
      strategy: "auto",
      profile: "plain",
      top_k: 8,
      max_steps: 8,
      max_tokens: 100000,
      answer_format: "prose",
    };
    expect(await startAsk(req)).toEqual({ run_id: "r1" });
    const [url, init = {}] = fetchMock.mock.calls[0]!;
    expect(url).toBe("/ask");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("content-type")).toBe("application/json");
    expect(JSON.parse(init.body as string)).toEqual(req);
  });
});
