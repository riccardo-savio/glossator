-- Evaluation runs and their per-run scores (one row per question × strategy × profile).
CREATE TABLE eval_runs (
    id         text        PRIMARY KEY,
    dataset    text        NOT NULL,
    kind       text        NOT NULL,
    config     jsonb       NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Metrics that do not apply (or every metric, for a failed run) are NULL.
CREATE TABLE eval_results (
    eval_id           text REFERENCES eval_runs ON DELETE CASCADE,
    question_id       text,
    strategy          text,
    profile           text,
    corpus_id         text,
    run_id            text,
    tags              text[],
    ok                boolean,
    error             text,
    answer            text,
    support_recall    double precision,
    exact_match       double precision,
    f1                double precision,
    correct           boolean,
    faithful          boolean,
    citations         int,
    dropped_citations int,
    prompt_tokens     int,
    completion_tokens int,
    llm_calls         int,
    steps             int,
    chunks_seen       int,
    latency_ms        double precision,
    overhead_ms       double precision,
    budget_exhausted  boolean,
    PRIMARY KEY (eval_id, question_id, strategy, profile)
);
