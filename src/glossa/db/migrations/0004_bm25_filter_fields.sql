-- Index the filter columns (corpus_id, profile) as literal fields so ParadeDB pushes them
-- into the Tantivy query. Without them the planner intersects the BM25 scan with a btree
-- bitmap, which pg_search 0.26.8 fails on for multi-term queries over a multi-segment
-- index ("bitmap intersection stream ... claimed twice").
DROP INDEX IF EXISTS chunks_bm25;

CREATE INDEX chunks_bm25 ON chunks USING bm25 (
    id,
    (text_it::pdb.simple('stemmer=italian')),
    (text_en::pdb.simple('stemmer=english')),
    (corpus_id::pdb.literal),
    (profile::pdb.literal)
);
