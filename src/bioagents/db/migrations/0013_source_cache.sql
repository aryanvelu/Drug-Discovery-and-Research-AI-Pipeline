-- Response bodies from the public sources (ClinicalTrials.gov, ChEMBL, Open Targets, STRING, Reactome,
-- the variant normalisers, gnomAD, HGNC/UniProt), kept in Postgres beside the on-disk cache rather than
-- instead of it. `src/bioagents/sources/cache.py` reads the disk first and this table second, and writes
-- a body to both; a machine whose cache directory is cold -- a fresh container, a second worker, a
-- laptop that cleared /tmp -- answers from here instead of asking the source again.
--
-- `source` is the cache directory the body belongs to ('ctgov', 'chembl', 'opentargets', 'string',
-- 'reactome', 'variants', 'gnomad', 'genomics', 'identity'), and `cache_key` is the same SHA-256 of the
-- request URL that names the file on disk (`genomics.cache.cache_key`), which has credential and contact
-- parameters removed before it is hashed. So no API key and no contact address reaches this table, and a
-- row here and a file on disk are the same body under the same name.
--
-- `gene` is the gene symbol a prefetch was fetching when the body arrived, or NULL for a body fetched by
-- a specialist asking for itself. It is for reading the table ("what did we fetch for TREM2"), not for
-- looking a body up: the key alone decides that.
--
-- Mutable on purpose, like the rate-limit tables of 0011 and unlike the dossier and the ledger: a row is
-- overwritten every time the body behind its URL is fetched again, so `forbid_change()` must NOT be put
-- on it. Nothing here is evidence -- every claim still cites a chunk, and a cached body is only a copy of
-- what the source served -- so the whole table can be truncated without losing a fact, at the cost of the
-- next question fetching again.
--
-- Idempotent, like 0009, 0011 and 0012: CREATE TABLE and CREATE INDEX use IF NOT EXISTS, so a second
-- apply is a no-op.

CREATE TABLE IF NOT EXISTS source_cache (
  source     TEXT NOT NULL,
  cache_key  TEXT NOT NULL,
  gene       TEXT,
  body       BYTEA NOT NULL,
  fetched_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (source, cache_key)
);

-- Every read is "this body, if it is younger than the lifetime", and the purge is "everything older than
-- the lifetime", so both want the age beside the key.
CREATE INDEX IF NOT EXISTS source_cache_fetched_at ON source_cache (fetched_at);

-- Only the rows a prefetch attributed to a gene can be read by gene, so the index holds only those.
CREATE INDEX IF NOT EXISTS source_cache_gene ON source_cache (gene) WHERE gene IS NOT NULL;
