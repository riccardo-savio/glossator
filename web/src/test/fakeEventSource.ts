// Replaces globalThis.EventSource in tests; tracks every instance created.
type Listener = (e: Event) => void;

export class FakeEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  static instances: FakeEventSource[] = [];

  readonly url: string;
  closed = false;
  readyState: number = FakeEventSource.CONNECTING;
  private listeners = new Map<string, Listener[]>();

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  static install(): void {
    FakeEventSource.instances = [];
    globalThis.EventSource = FakeEventSource as unknown as typeof EventSource;
  }

  static get open(): FakeEventSource[] {
    return FakeEventSource.instances.filter((i) => !i.closed);
  }

  addEventListener(type: string, fn: Listener): void {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }

  close(): void {
    this.closed = true;
    this.readyState = FakeEventSource.CLOSED;
  }

  // The connection was established (the browser fires "open").
  opened(): void {
    this.readyState = FakeEventSource.OPEN;
    this.dispatch("open", new Event("open"));
  }

  emit(type: string, data: unknown): void {
    this.dispatch(type, new MessageEvent(type, { data: JSON.stringify(data) }));
  }

  // A transient error: the browser keeps retrying (CONNECTING).
  fail(): void {
    this.readyState = FakeEventSource.CONNECTING;
    this.dispatch("error", new Event("error"));
  }

  // A fatal error (e.g. a non-event-stream response): the browser closes the
  // connection for good and fires one "error" with readyState CLOSED.
  failClosed(): void {
    this.readyState = FakeEventSource.CLOSED;
    this.dispatch("error", new Event("error"));
  }

  private dispatch(type: string, ev: Event): void {
    if (this.closed) return;
    for (const fn of this.listeners.get(type) ?? []) fn(ev);
  }
}
