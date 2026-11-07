-- Agent 13 needs its own finding kind. It records which Reactome pathways a gene's protein is a member of,
-- and those memberships were being filed as 'other' with the real kind buried in the payload
-- (payload.subkind = 'pathway_membership'), which defeats the point of the dossier: "every pathway finding
-- for APP" should be a query, not a JSON scan. Owner's decision, contract 18.40 item 1.
--
-- This only widens the allowed set. The tier rules of 0003 are keyed on evidence_tier, not on kind, so
-- nothing else changes, and graph_edges.object_type already accepts 'pathway'. No existing row moves:
-- a row written as 'other' stays 'other', because the table is append-only.

ALTER TABLE dossier_findings DROP CONSTRAINT dossier_findings_kind_check;

ALTER TABLE dossier_findings ADD CONSTRAINT dossier_findings_kind_check CHECK (
  kind IN ('literature_claim','expression_result','structure','variant','compound','target','pathway','other'));
