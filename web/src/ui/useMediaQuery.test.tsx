import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { useMediaQuery } from "./useMediaQuery";

function Probe() {
  return <p data-testid="m">{String(useMediaQuery("(min-width: 1200px)"))}</p>;
}

afterEach(() => {
  delete (window as { matchMedia?: unknown }).matchMedia;
});

describe("useMediaQuery", () => {
  it("is false without matchMedia", () => {
    render(<Probe />);
    expect(screen.getByTestId("m").textContent).toBe("false");
  });

  it("follows the media query", () => {
    let matches = false;
    const listeners = new Set<() => void>();
    window.matchMedia = ((query: string) => ({
      media: query,
      get matches() {
        return matches;
      },
      addEventListener: (_: string, l: () => void) => listeners.add(l),
      removeEventListener: (_: string, l: () => void) => listeners.delete(l),
    })) as unknown as typeof window.matchMedia;
    render(<Probe />);
    expect(screen.getByTestId("m").textContent).toBe("false");
    matches = true;
    act(() => listeners.forEach((l) => l()));
    expect(screen.getByTestId("m").textContent).toBe("true");
  });
});
