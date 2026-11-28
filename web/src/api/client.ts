import type {
  AskRequest,
  ChunkOut,
  CorpusInfo,
  RunDetail,
  RunSummary,
} from "./types";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function detailMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const msgs = detail
      .map((d) => (d as { msg?: unknown } | null)?.msg)
      .filter((m): m is string => typeof m === "string");
    if (msgs.length > 0) return msgs.join("; ");
  }
  return `HTTP ${status}`;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body: unknown = await res.json().catch(() => null);
    throw new ApiError(res.status, detailMessage(body, res.status));
  }
  return (await res.json()) as T;
}

export function listCorpora(): Promise<CorpusInfo[]> {
  return request("/corpora");
}

export function getChunk(id: string): Promise<ChunkOut> {
  return request(`/chunks/${encodeURIComponent(id)}`);
}

export function listRuns(o: { limit: number; excludeEval: boolean }): Promise<RunSummary[]> {
  return request(`/runs?limit=${o.limit}&exclude_eval=${o.excludeEval}`);
}

export function getRun(id: string, signal?: AbortSignal): Promise<RunDetail> {
  return request(`/runs/${encodeURIComponent(id)}`, { signal });
}

export function startAsk(req: AskRequest): Promise<{ run_id: string }> {
  return request("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
}

export function runEventsUrl(id: string): string {
  return `/runs/${encodeURIComponent(id)}/events`;
}
