-- Closes evidence holes found in review of 0002: a finding must be backed by evidence
-- of its own tier, and citations behind a finding cannot change.

ALTER TABLE dossier_findings ADD CONSTRAINT dossier_findings_tier_evidence CHECK (
  (evidence_tier = 'literature' AND chunk_id IS NULL AND cardinality(citation_ids) > 0)
  OR (evidence_tier <> 'literature' AND chunk_id IS NOT NULL));
ALTER TABLE dossier_findings ADD CONSTRAINT dossier_findings_statement_text CHECK (length(btrim(statement)) > 0);

CREATE UNIQUE INDEX documents_agent_one_per_title ON documents (title) WHERE source = 'agent';
CREATE INDEX dossier_findings_citations ON dossier_findings USING gin (citation_ids);

CREATE FUNCTION check_finding_evidence() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.chunk_id IS NOT NULL AND NOT EXISTS (
       SELECT 1 FROM chunks c JOIN documents d ON d.id = c.document_id
       WHERE c.id = NEW.chunk_id AND c.evidence_tier = NEW.evidence_tier AND d.source = 'agent') THEN
    RAISE EXCEPTION 'finding chunk must be a write-back chunk of the same evidence tier';
  END IF;
  IF EXISTS (
       SELECT 1 FROM unnest(NEW.citation_ids) AS u(id) LEFT JOIN citations c ON c.id = u.id
       WHERE c.id IS NULL
          OR (NEW.evidence_tier = 'literature' AND (c.run_id <> NEW.run_id OR c.claim <> NEW.statement))) THEN
    RAISE EXCEPTION 'citation_ids must exist and, for literature findings, belong to this run and statement';
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER dossier_findings_check_evidence BEFORE INSERT ON dossier_findings
  FOR EACH ROW EXECUTE FUNCTION check_finding_evidence();

CREATE FUNCTION check_agent_chunk_tier() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.evidence_tier = 'literature'
     AND (SELECT source FROM documents WHERE id = NEW.document_id) = 'agent' THEN
    RAISE EXCEPTION 'a dossier document cannot hold literature chunks';
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER chunks_agent_tier BEFORE INSERT OR UPDATE OF evidence_tier, document_id ON chunks
  FOR EACH ROW EXECUTE FUNCTION check_agent_chunk_tier();

CREATE FUNCTION protect_cited() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF EXISTS (SELECT 1 FROM dossier_findings WHERE citation_ids @> ARRAY[OLD.id]) THEN
    RAISE EXCEPTION 'citation % backs a dossier finding', OLD.id;
  END IF;
  IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER citations_protect_cited BEFORE UPDATE OR DELETE ON citations
  FOR EACH ROW EXECUTE FUNCTION protect_cited();
CREATE TRIGGER citations_no_truncate BEFORE TRUNCATE ON citations
  FOR EACH STATEMENT EXECUTE FUNCTION forbid_change();

-- APOE4 is how much of this literature names the gene; a word-boundary match on APOE misses it.
UPDATE genes SET aliases = aliases || ARRAY['APOE4','ApoE4'] WHERE hgnc_id = 'HGNC:613';
