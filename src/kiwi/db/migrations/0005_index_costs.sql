-- Token cost of building an index, per document, profile and kind of work.
CREATE TABLE index_costs (
    document_id       uuid   NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    profile           text   NOT NULL,
    kind              text   NOT NULL CHECK (kind IN ('embed', 'context')),
    prompt_tokens     bigint NOT NULL DEFAULT 0,
    completion_tokens bigint NOT NULL DEFAULT 0,
    calls             int    NOT NULL DEFAULT 0,
    PRIMARY KEY (document_id, profile, kind)
);
