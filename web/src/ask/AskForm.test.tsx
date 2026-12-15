import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";
import * as client from "../api/client";
import type { CorpusInfo } from "../api/types";
import { corpora } from "../test/fixtures";
import { AskForm } from "./AskForm";

let startAsk: MockInstance<typeof client.startAsk>;

beforeEach(() => {
  startAsk = vi.spyOn(client, "startAsk");
});

afterEach(() => {
  vi.restoreAllMocks();
});

const withCorpus = (extra: CorpusInfo): CorpusInfo[] => [...corpora(), extra];

describe("AskForm", () => {
  it("submits the exact request with the defaults", async () => {
    startAsk.mockResolvedValue({ run_id: "r1" });
    const onStarted = vi.fn();
    render(<AskForm corpora={corpora()} onStarted={onStarted} />);
    expect(screen.getByText("Advanced").closest("details")?.open).toBe(false);
    await userEvent.type(screen.getByLabelText("Question"), "Quando il trattamento è lecito?");
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(startAsk).toHaveBeenCalledWith({
      question: "Quando il trattamento è lecito?",
      corpus_id: "gdpr",
      profile: "plain",
      strategy: "auto",
      top_k: 8,
      max_steps: 8,
      max_tokens: 100000,
      answer_format: "prose",
    });
    expect(onStarted).toHaveBeenCalledWith("r1");
  });

  it("disables corpora without indexed profiles", () => {
    const empty = { id: "empty", name: "empty", language: "en", profiles: [] };
    const zero = { id: "zero", name: "zero", language: "en", profiles: [{ name: "plain", chunks: 0 }] };
    render(<AskForm corpora={[empty, ...withCorpus(zero)]} onStarted={vi.fn()} />);
    const corpus = screen.getByLabelText<HTMLSelectElement>("Corpus");
    expect(screen.getByRole<HTMLOptionElement>("option", { name: "empty (not indexed)" }).disabled).toBe(true);
    expect(screen.getByRole<HTMLOptionElement>("option", { name: "zero (not indexed)" }).disabled).toBe(true);
    expect(screen.getByRole<HTMLOptionElement>("option", { name: "gdpr" }).disabled).toBe(false);
    expect(corpus.value).toBe("gdpr");
  });

  it("offers only profiles with chunks", async () => {
    const ai = {
      id: "aiact",
      name: "aiact",
      language: "en",
      profiles: [
        { name: "plain", chunks: 0 },
        { name: "contextual", chunks: 12 },
      ],
    };
    render(<AskForm corpora={withCorpus(ai)} onStarted={vi.fn()} />);
    const profile = screen.getByLabelText<HTMLSelectElement>("Profile");
    expect([...profile.options].map((o) => o.value)).toEqual(["plain"]);
    await userEvent.selectOptions(screen.getByLabelText("Corpus"), "aiact");
    expect([...profile.options].map((o) => o.value)).toEqual(["contextual"]);
    expect(profile.value).toBe("contextual");
  });

  it("cannot submit a blank question", async () => {
    render(<AskForm corpora={corpora()} onStarted={vi.fn()} />);
    const ask = screen.getByRole("button", { name: "Ask" });
    expect(ask).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Question"), "   ");
    expect(ask).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Question"), "x");
    expect(ask).toBeEnabled();
  });

  it("shows the API error when the ask is refused", async () => {
    startAsk.mockRejectedValue(new client.ApiError(422, "unknown profile 'plain'"));
    const onStarted = vi.fn();
    render(<AskForm corpora={corpora()} onStarted={onStarted} />);
    await userEvent.type(screen.getByLabelText("Question"), "q");
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("unknown profile 'plain'");
    expect(onStarted).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Ask" })).toBeEnabled();
  });
});

describe("AskForm strategies", () => {
  it("offers long-context after the other strategies", () => {
    render(<AskForm corpora={corpora()} onStarted={vi.fn()} />);
    const strategy = screen.getByLabelText<HTMLSelectElement>("Strategy");
    expect([...strategy.options].map((o) => o.value)).toEqual([
      "auto",
      "dense",
      "hybrid",
      "hybrid+rerank",
      "agentic",
      "long-context",
    ]);
  });
});
