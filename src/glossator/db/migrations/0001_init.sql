CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE TABLE glossator_meta (key text PRIMARY KEY, value text NOT NULL);
INSERT INTO glossator_meta (key, value) VALUES ('embed_dim', '{embed_dim}');

CREATE TABLE corpora (
    id text PRIMARY KEY,
    name text NOT NULL,
    language text NOT NULL CHECK (language IN ('it', 'en'))
);

CREATE TABLE documents (
    id uuid PRIMARY KEY,
    corpus_id text NOT NULL REFERENCES corpora (id),
    source text NOT NULL,
    title text,
    content_hash text NOT NULL,
    raw text,
    UNIQUE (corpus_id, source)
);

CREATE TABLE sections (
    id uuid PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    parent_id uuid,
    key text NOT NULL,
    kind text NOT NULL,
    label text,
    heading text,
    text text NOT NULL,
    ordinal int NOT NULL,
    UNIQUE (document_id, key)
);

CREATE TABLE section_refs (
    src_section_id uuid NOT NULL REFERENCES sections (id) ON DELETE CASCADE,
    raw text NOT NULL,
    target_key text,
    dst_section_id uuid,
    external boolean NOT NULL DEFAULT false
);

CREATE TABLE chunks (
    id uuid PRIMARY KEY,
    section_id uuid NOT NULL REFERENCES sections (id) ON DELETE CASCADE,
    document_id uuid NOT NULL,
    corpus_id text NOT NULL,
    profile text NOT NULL,
    ordinal int NOT NULL,
    heading text,
    text text NOT NULL,
    context text,
    text_it text,
    text_en text,
    embedding vector({embed_dim})
);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX chunks_bm25 ON chunks USING bm25 (
    id,
    (text_it::pdb.simple('stemmer=italian')),
    (text_en::pdb.simple('stemmer=english'))
) WITH (key_field = 'id');
