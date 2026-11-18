-- Document order of sections (index in the list given to replace_sections).
ALTER TABLE sections ADD COLUMN position int NOT NULL DEFAULT 0;
ALTER TABLE sections ALTER COLUMN position DROP DEFAULT;

CREATE INDEX chunks_corpus_profile_idx ON chunks (corpus_id, profile);
CREATE INDEX chunks_document_idx ON chunks (document_id);
CREATE INDEX chunks_section_idx ON chunks (section_id);
CREATE INDEX section_refs_src_idx ON section_refs (src_section_id);
CREATE INDEX sections_document_idx ON sections (document_id);
