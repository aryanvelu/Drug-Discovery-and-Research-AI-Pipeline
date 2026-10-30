CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
  id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  source        TEXT NOT NULL CHECK (source IN ('pubmed','pmc')),
  pmid          TEXT UNIQUE,
  pmcid         TEXT UNIQUE,
  doi           TEXT,
  title         TEXT NOT NULL,
  authors       JSONB NOT NULL DEFAULT '[]',          -- [{"family": "...", "given": "..."}]
  journal       TEXT,
  pub_year      INT  NOT NULL CHECK (pub_year >= 2020),
  pub_date      DATE,
  abstract      TEXT,
  license       TEXT,
  has_full_text BOOLEAN NOT NULL DEFAULT FALSE,
  url           TEXT,
  fetched_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK (pmid IS NOT NULL OR pmcid IS NOT NULL)
);

CREATE TABLE chunks (
  id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,   -- this is the citable "chunk ID"
  document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  chunk_index   INT NOT NULL,
  section       TEXT NOT NULL,                                     -- abstract, introduction, methods, results, discussion, other
  text          TEXT NOT NULL,
  evidence_tier TEXT NOT NULL CHECK (evidence_tier IN ('literature','database','computational_prediction')),
  gene_ids      TEXT[] NOT NULL DEFAULT '{}',
  embedding     vector(1536),
  token_count   INT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (document_id, chunk_index)
);
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_gene_ids_gin  ON chunks USING gin (gene_ids);
CREATE INDEX chunks_text_fts      ON chunks USING gin (to_tsvector('english', text));

CREATE TABLE runs (
  id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  agent       TEXT NOT NULL,
  model       TEXT NOT NULL,
  status      TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running','ok','error','max_steps','refused')),
  config      JSONB NOT NULL DEFAULT '{}',
  input       JSONB NOT NULL DEFAULT '{}',
  output      JSONB,
  started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ
);

CREATE TABLE run_steps (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id      UUID NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  step_index  INT  NOT NULL,
  kind        TEXT NOT NULL CHECK (kind IN ('llm','tool','guard')),
  name        TEXT NOT NULL,
  inputs      JSONB NOT NULL DEFAULT '{}',
  output      JSONB,
  error       TEXT,
  duration_ms INT NOT NULL,
  meta        JSONB NOT NULL DEFAULT '{}',
  started_at  TIMESTAMPTZ NOT NULL,
  UNIQUE (run_id, step_index)
);

CREATE TABLE citations (
  id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id           UUID   NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  document_id      BIGINT NOT NULL REFERENCES documents(id),
  chunk_id         BIGINT REFERENCES chunks(id),
  kind             TEXT NOT NULL CHECK (kind IN ('quote','metadata')),
  claim            TEXT NOT NULL,
  quote            TEXT,
  quote_word_count INT,
  ref_number       INT NOT NULL,
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK (
    (kind = 'quote' AND chunk_id IS NOT NULL AND quote IS NOT NULL AND quote_word_count IS NOT NULL AND quote_word_count BETWEEN 1 AND 40)
    OR (kind = 'metadata' AND quote IS NULL)
  )
);
