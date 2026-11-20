-- content_hash of the raw HTML the current sections were built from (NULL: never indexed).
-- Lets ingestion detect an index left stale by a run that saved new content and then failed.
ALTER TABLE documents ADD COLUMN indexed_hash text;
