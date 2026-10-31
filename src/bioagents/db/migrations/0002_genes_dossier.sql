-- Genes, the append-only gene dossier, and the per-gene evidence graph.

-- Agent findings are written back as chunks of one synthetic per-gene document.
ALTER TABLE documents DROP CONSTRAINT documents_source_check;
ALTER TABLE documents ADD CONSTRAINT documents_source_check CHECK (source IN ('pubmed','pmc','agent'));
ALTER TABLE documents DROP CONSTRAINT documents_check;
ALTER TABLE documents ADD CONSTRAINT documents_id_check CHECK (pmid IS NOT NULL OR pmcid IS NOT NULL OR source = 'agent');

CREATE TABLE genes (
  hgnc_id    TEXT PRIMARY KEY CHECK (hgnc_id ~ '^HGNC:[0-9]+$'),
  symbol     TEXT NOT NULL UNIQUE,
  ensembl_id TEXT NOT NULL UNIQUE,
  uniprot_id TEXT,
  name       TEXT NOT NULL,
  aliases    TEXT[] NOT NULL DEFAULT '{}'    -- only unambiguous terms; used to tag chunks
);

-- IDs checked against rest.genenames.org on 2026-10-30.
INSERT INTO genes (hgnc_id, symbol, ensembl_id, uniprot_id, name, aliases) VALUES
  ('HGNC:613',   'APOE',  'ENSG00000130203', 'P02649', 'apolipoprotein E', ARRAY['ApoE','apolipoprotein E']),
  ('HGNC:17761', 'TREM2', 'ENSG00000095970', 'Q9NZC2', 'triggering receptor expressed on myeloid cells 2', ARRAY['TREM-2']),
  ('HGNC:6893',  'MAPT',  'ENSG00000186868', 'P10636', 'microtubule associated protein tau', ARRAY['tau protein','microtubule-associated protein tau']),
  ('HGNC:620',   'APP',   'ENSG00000142192', 'P05067', 'amyloid beta precursor protein', ARRAY['amyloid precursor protein','amyloid beta precursor protein']),
  ('HGNC:11138', 'SNCA',  'ENSG00000145335', 'P37840', 'synuclein alpha', ARRAY['alpha-synuclein','α-synuclein']),
  ('HGNC:18618', 'LRRK2', 'ENSG00000188906', 'Q5S007', 'leucine rich repeat kinase 2', ARRAY['PARK8']),
  ('HGNC:4177',  'GBA1',  'ENSG00000177628', 'P04062', 'glucosylceramidase beta 1', ARRAY['GBA','glucocerebrosidase']);

CREATE TABLE dossier_findings (
  id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  hgnc_id       TEXT NOT NULL REFERENCES genes(hgnc_id),
  kind          TEXT NOT NULL CHECK (kind IN ('literature_claim','expression_result','structure','variant','other')),
  evidence_tier TEXT NOT NULL CHECK (evidence_tier IN ('literature','database','computational_prediction')),
  statement     TEXT NOT NULL CHECK (length(statement) > 0),
  payload       JSONB NOT NULL DEFAULT '{}',
  source_agent  TEXT NOT NULL,
  run_id        UUID NOT NULL REFERENCES runs(id),
  provenance    JSONB NOT NULL,               -- source, tool_version, parameters, timestamp
  citation_ids  BIGINT[] NOT NULL DEFAULT '{}',
  chunk_id      BIGINT REFERENCES chunks(id), -- write-back chunk (non-literature findings only)
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK (kind <> 'literature_claim' OR (evidence_tier = 'literature' AND cardinality(citation_ids) > 0)),
  CHECK (evidence_tier = 'literature' OR chunk_id IS NOT NULL)
);
CREATE INDEX dossier_findings_gene ON dossier_findings (hgnc_id, created_at);

-- Every edge must point at the finding that justifies it, so any edge traces back to its evidence.
CREATE TABLE graph_edges (
  id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  subject_type TEXT NOT NULL CHECK (subject_type IN ('gene','disease','variant','paper','dataset','structure','compound','pathway')),
  subject_id   TEXT NOT NULL,
  predicate    TEXT NOT NULL CHECK (predicate ~ '^[a-z][a-z_]{0,63}$'),
  object_type  TEXT NOT NULL CHECK (object_type IN ('gene','disease','variant','paper','dataset','structure','compound','pathway')),
  object_id    TEXT NOT NULL,
  finding_id   BIGINT NOT NULL REFERENCES dossier_findings(id),
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX graph_edges_subject ON graph_edges (subject_type, subject_id);
CREATE INDEX graph_edges_object  ON graph_edges (object_type, object_id);

CREATE FUNCTION forbid_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
END $$;
CREATE TRIGGER dossier_findings_append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON dossier_findings
  FOR EACH STATEMENT EXECUTE FUNCTION forbid_change();
CREATE TRIGGER graph_edges_append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON graph_edges
  FOR EACH STATEMENT EXECUTE FUNCTION forbid_change();
