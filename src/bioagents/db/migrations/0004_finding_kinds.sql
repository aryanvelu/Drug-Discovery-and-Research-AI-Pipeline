-- Wave 6 needs two more finding kinds. Agent 11 records what ChEMBL measured about a compound against
-- a gene's protein, and agent 12 records what Open Targets says about a gene as a drug target. Both were
-- being filed as 'other' with the real kind buried in the payload, which defeats the point of the
-- dossier: "every compound finding for APOE" should be a query, not a JSON scan.
--
-- This only widens the allowed set. The tier rules of 0003 are keyed on evidence_tier, not on kind, so
-- nothing else changes, and graph_edges.subject_type already accepts 'compound'. No existing row moves:
-- a row written as 'other' stays 'other', because the table is append-only.

ALTER TABLE dossier_findings DROP CONSTRAINT dossier_findings_kind_check;

ALTER TABLE dossier_findings ADD CONSTRAINT dossier_findings_kind_check CHECK (
  kind IN ('literature_claim','expression_result','structure','variant','compound','target','other'));
