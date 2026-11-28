import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";
import * as client from "../api/client";
import type { RunDetail } from "../api/types";
import { FakeEventSource } from "../test/fakeEventSource";
import { loadRun } from "../test/fixtures";
import { POLL_FALLBACK_MS, STALE_MS } from "./runState";
import { useRun } from "./useRun";

const done = loadRun("hybrid");
const running = (id = done.run_id, n = 1): RunDetail => ({
  ...done,
  run_id: id,
  status: "PENDING",
  result: null,
  steps: done.steps.slice(0, n),
});

let getRun: MockInstance<typeof client.getRun>;

// Lets pending promise callbacks run inside act, with fake timers active.
const flush = () => act(async () => {});

beforeEach(() => {
  FakeEventSource.install();
  getRun = vi.spyOn(client, "getRun");
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("useRun", () => {
  it("opens no EventSource for a terminal run", async () => {
    getRun.mockResolvedValue(done);
    const { result } = renderHook(() => useRun(done.run_id));
    await waitFor(() => expect(result.current.status).toBe(done.status));
    expect(FakeEventSource.instances).toHaveLength(0);
    expect(result.current.stale).toBe(false);
  });

  it("adds streamed steps and closes on done", async () => {
    getRun.mockResolvedValue(running());
    const { result } = renderHook(() => useRun(done.run_id));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0]!;
    expect(es.url).toBe(client.runEventsUrl(done.run_id));
    act(() => es.emit("step", done.steps[1]));
    expect(result.current.steps).toHaveLength(2);
    act(() => es.emit("done", done));
    expect(result.current.steps).toEqual(done.steps);
    expect(result.current.status).toBe(done.status);
    expect(es.closed).toBe(true);
  });

  it("falls back to polling after 3 stream errors", async () => {
    vi.useFakeTimers();
    getRun.mockResolvedValue(running());
    const { result } = renderHook(() => useRun(done.run_id));
    await flush();
    const es = FakeEventSource.instances[0]!;
    act(() => es.fail());
    act(() => es.fail());
    expect(es.closed).toBe(false);
    act(() => es.fail());
    expect(es.closed).toBe(true);
    expect(getRun).toHaveBeenCalledTimes(1);

    getRun.mockResolvedValue(running(done.run_id, 2));
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS));
    expect(getRun).toHaveBeenCalledTimes(2);
    expect(result.current.steps).toHaveLength(2);

    getRun.mockResolvedValue(done);
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS));
    expect(getRun).toHaveBeenCalledTimes(3);
    expect(result.current.status).toBe(done.status);

    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS * 3));
    expect(getRun).toHaveBeenCalledTimes(3);
  });

  it("falls back to polling after a single error when the browser closed the stream", async () => {
    vi.useFakeTimers();
    getRun.mockResolvedValue(running());
    const { result } = renderHook(() => useRun(done.run_id));
    await flush();
    const es = FakeEventSource.instances[0]!;
    act(() => es.failClosed());
    expect(es.closed).toBe(true);

    getRun.mockResolvedValue(running(done.run_id, 2));
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS));
    expect(result.current.steps).toHaveLength(2);
  });

  it("resets the error count after an open", async () => {
    getRun.mockResolvedValue(running());
    renderHook(() => useRun(done.run_id));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0]!;
    act(() => es.fail());
    act(() => es.fail());
    act(() => es.opened());
    act(() => es.fail());
    act(() => es.fail());
    expect(es.closed).toBe(false);
  });

  it("resets the error count after a successful message", async () => {
    getRun.mockResolvedValue(running());
    renderHook(() => useRun(done.run_id));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0]!;
    act(() => es.fail());
    act(() => es.fail());
    act(() => es.emit("step", done.steps[1]));
    act(() => es.fail());
    act(() => es.fail());
    expect(es.closed).toBe(false);
  });

  it("is stale after 180 s without a new step, not after one", async () => {
    vi.useFakeTimers();
    getRun.mockResolvedValue(running());
    const { result } = renderHook(() => useRun(done.run_id));
    await flush();
    const es = FakeEventSource.instances[0]!;

    await act(() => vi.advanceTimersByTimeAsync(STALE_MS - 1000));
    expect(result.current.stale).toBe(false);
    act(() => es.emit("step", done.steps[1]));
    await act(() => vi.advanceTimersByTimeAsync(STALE_MS - 1000));
    expect(result.current.stale).toBe(false);
    await act(() => vi.advanceTimersByTimeAsync(2000));
    expect(result.current.stale).toBe(true);
    expect(result.current.elapsedMs).toBeGreaterThan(0);
  });

  it("closes the stream of run A when switching to run B and drops A's late steps", async () => {
    getRun.mockImplementation((id) => Promise.resolve(running(id)));
    const { result, rerender } = renderHook(({ id }) => useRun(id), {
      initialProps: { id: "run-a" },
    });
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const a = FakeEventSource.instances[0]!;
    rerender({ id: "run-b" });
    expect(a.closed).toBe(true);
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    const b = FakeEventSource.instances[1]!;
    expect(b.url).toBe(client.runEventsUrl("run-b"));

    act(() => a.emit("step", done.steps[1]));
    expect(result.current.steps).toHaveLength(1);
    act(() => b.emit("step", done.steps[1]));
    expect(result.current.steps).toHaveLength(2);
  });

  it("ignores a late getRun response for a previous run", async () => {
    let resolveA!: (d: RunDetail) => void;
    getRun.mockImplementation((id) =>
      id === "run-a"
        ? new Promise<RunDetail>((r) => (resolveA = r))
        : Promise.resolve(running(id)),
    );
    const { result, rerender } = renderHook(({ id }) => useRun(id), {
      initialProps: { id: "run-a" },
    });
    rerender({ id: "run-b" });
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    await act(async () => resolveA(running("run-a", 3)));
    expect(result.current.detail?.run_id).toBe("run-b");
    expect(FakeEventSource.instances).toHaveLength(1);
  });

  it("retries a failed first load, then streams", async () => {
    vi.useFakeTimers();
    getRun.mockRejectedValueOnce(new Error("boom")).mockResolvedValue(running());
    const { result } = renderHook(() => useRun(done.run_id));
    await flush();
    expect(result.current.error).toBe("boom");
    expect(FakeEventSource.instances).toHaveLength(0);
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS));
    expect(getRun).toHaveBeenCalledTimes(2);
    expect(result.current.error).toBeNull();
    expect(FakeEventSource.instances).toHaveLength(1);
  });

  it("stops polling on a 404", async () => {
    vi.useFakeTimers();
    getRun.mockResolvedValueOnce(running());
    const { result } = renderHook(() => useRun(done.run_id));
    await flush();
    act(() => FakeEventSource.instances[0]!.fail());
    act(() => FakeEventSource.instances[0]!.fail());
    act(() => FakeEventSource.instances[0]!.fail());
    getRun.mockRejectedValue(new client.ApiError(404, "gone"));
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS));
    expect(result.current.notFound).toBe(true);
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS * 3));
    expect(getRun).toHaveBeenCalledTimes(2);
  });

  it("keeps the stream open on a malformed event", async () => {
    getRun.mockResolvedValue(running());
    const { result } = renderHook(() => useRun(done.run_id));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0]!;
    act(() => es.emit("step", undefined));
    expect(result.current.error).toBe("Malformed step event");
    expect(es.closed).toBe(false);
    act(() => es.emit("step", done.steps[1]));
    expect(result.current.steps).toHaveLength(2);
  });

  it("aborts the in-flight request and stops polling on unmount", async () => {
    vi.useFakeTimers();
    getRun.mockResolvedValue(running());
    const { unmount } = renderHook(() => useRun(done.run_id));
    await flush();
    for (let i = 0; i < 3; i++) act(() => FakeEventSource.instances[0]!.fail());
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS));
    expect(getRun).toHaveBeenCalledTimes(2);
    const signal = getRun.mock.calls[1]![1]!;
    expect(signal.aborted).toBe(false);
    unmount();
    expect(signal.aborted).toBe(true);
    await vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS * 3);
    expect(getRun).toHaveBeenCalledTimes(2);
  });

  it("clears the ticker on unmount", async () => {
    vi.useFakeTimers();
    getRun.mockResolvedValue(running());
    const { unmount } = renderHook(() => useRun(done.run_id));
    await flush();
    expect(vi.getTimerCount()).toBeGreaterThan(0);
    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("stops the poll of run A when switching to run B", async () => {
    vi.useFakeTimers();
    getRun.mockImplementation((id) => Promise.resolve(running(id)));
    const { rerender } = renderHook(({ id }) => useRun(id), { initialProps: { id: "run-a" } });
    await flush();
    for (let i = 0; i < 3; i++) act(() => FakeEventSource.instances[0]!.fail());
    rerender({ id: "run-b" });
    await flush();
    getRun.mockClear();
    await act(() => vi.advanceTimersByTimeAsync(POLL_FALLBACK_MS * 3));
    expect(getRun).not.toHaveBeenCalled();
  });

  it("reports notFound on a 404", async () => {
    getRun.mockRejectedValue(new client.ApiError(404, "not found"));
    const { result } = renderHook(() => useRun("missing"));
    await waitFor(() => expect(result.current.notFound).toBe(true));
    expect(FakeEventSource.instances).toHaveLength(0);
  });
});
