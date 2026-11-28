import { useState, type FormEvent, type KeyboardEvent } from "react";
import { startAsk } from "../api/client";
import type { AnswerFormat, CorpusInfo, ProfileInfo, Strategy } from "../api/types";
import { ErrorBanner } from "../ui/ErrorBanner";
import { DEFAULT_ASK } from "./askDefaults";

const STRATEGIES: Strategy[] = ["auto", "dense", "hybrid", "hybrid+rerank", "agentic"];
const FORMATS: AnswerFormat[] = ["prose", "short"];

const indexed = (c: CorpusInfo): ProfileInfo[] => c.profiles.filter((p) => p.chunks > 0);

interface Props {
  corpora: CorpusInfo[];
  onStarted: (runId: string) => void;
}

export function AskForm({ corpora, onStarted }: Props) {
  const [corpusId, setCorpusId] = useState(
    () => corpora.find((c) => indexed(c).length > 0)?.id ?? "",
  );
  const [profileChoice, setProfileChoice] = useState("");
  const [strategy, setStrategy] = useState<Strategy>(DEFAULT_ASK.strategy);
  const [topK, setTopK] = useState(String(DEFAULT_ASK.top_k));
  const [maxSteps, setMaxSteps] = useState(String(DEFAULT_ASK.max_steps));
  const [maxTokens, setMaxTokens] = useState(String(DEFAULT_ASK.max_tokens));
  const [answerFormat, setAnswerFormat] = useState<AnswerFormat>(DEFAULT_ASK.answer_format);
  const [question, setQuestion] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const corpus = corpora.find((c) => c.id === corpusId);
  const profiles = corpus ? indexed(corpus) : [];
  // A choice made on another corpus falls back to this corpus's first profile.
  const profile = profiles.some((p) => p.name === profileChoice)
    ? profileChoice
    : (profiles[0]?.name ?? "");
  const canSubmit = !submitting && profile !== "" && question.trim() !== "";

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!canSubmit) return;
    setSubmitting(true);
    setError(null);
    try {
      const { run_id } = await startAsk({
        question: question.trim(),
        corpus_id: corpusId,
        profile,
        strategy,
        top_k: Number(topK),
        max_steps: Number(maxSteps),
        max_tokens: Number(maxTokens),
        answer_format: answerFormat,
      });
      onStarted(run_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  function submitOnModEnter(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      e.currentTarget.form?.requestSubmit();
    }
  }

  return (
    <form className="ask-form" onSubmit={submit}>
      <div className="ask-options">
        <label className="field">
          <span>Corpus</span>
          <select value={corpusId} onChange={(e) => setCorpusId(e.target.value)}>
            {corpora.map((c) => {
              const ready = indexed(c).length > 0;
              return (
                <option key={c.id} value={c.id} disabled={!ready}>
                  {ready ? c.name : `${c.name} (not indexed)`}
                </option>
              );
            })}
          </select>
        </label>
        <label className="field">
          <span>Strategy</span>
          <select value={strategy} onChange={(e) => setStrategy(e.target.value as Strategy)}>
            {STRATEGIES.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Profile</span>
          <select value={profile} onChange={(e) => setProfileChoice(e.target.value)}>
            {profiles.map((p) => (
              <option key={p.name} value={p.name}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <details className="ask-advanced">
          <summary>Advanced</summary>
          <div className="ask-advanced-fields">
            <label className="field">
              <span>top_k</span>
              <input
                type="number"
                min={1}
                required
                value={topK}
                onChange={(e) => setTopK(e.target.value)}
              />
            </label>
            <label className="field">
              <span>max_steps</span>
              <input
                type="number"
                min={1}
                max={30}
                required
                value={maxSteps}
                onChange={(e) => setMaxSteps(e.target.value)}
              />
            </label>
            <label className="field">
              <span>max_tokens</span>
              <input
                type="number"
                min={1000}
                step={1000}
                required
                value={maxTokens}
                onChange={(e) => setMaxTokens(e.target.value)}
              />
            </label>
            <label className="field">
              <span>answer_format</span>
              <select
                value={answerFormat}
                onChange={(e) => setAnswerFormat(e.target.value as AnswerFormat)}
              >
                {FORMATS.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </details>
      </div>
      {corpus === undefined && (
        <p className="hint">No corpus is indexed yet: run "glossa ingest" first.</p>
      )}
      <div className="ask-question">
        <label className="visually-hidden" htmlFor="ask-question">
          Question
        </label>
        <textarea
          id="ask-question"
          rows={3}
          placeholder="Ask the corpus…"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={submitOnModEnter}
        />
        <button type="submit" className="primary" disabled={!canSubmit}>
          {submitting ? "Asking…" : "Ask"}
        </button>
      </div>
      {error !== null && <ErrorBanner message={error} />}
    </form>
  );
}
