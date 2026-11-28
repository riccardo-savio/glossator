// Replaces globalThis.EventSource in tests; tracks every instance created.
type Listener = (e: Event) => void;

export class FakeEventSource {
  static instances: FakeEventSource[] = [];

  readonly url: string;
  closed = false;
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
  }

  emit(type: string, data: unknown): void {
    this.dispatch(type, new MessageEvent(type, { data: JSON.stringify(data) }));
  }

  fail(): void {
    this.dispatch("error", new Event("error"));
  }

  private dispatch(type: string, ev: Event): void {
    if (this.closed) return;
    for (const fn of this.listeners.get(type) ?? []) fn(ev);
  }
}
