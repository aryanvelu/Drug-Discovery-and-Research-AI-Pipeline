-- The chunks.embedding column moves from 1024 dims (BAAI/bge-large-en-v1.5) to 1536, the native size of
-- OpenAI text-embedding-3-small, the default embedder. The column and its index must follow, because
-- pgvector fixes the dimension in the column type. chunks.embedding is the only vector column in this
-- schema, so nothing else changes size.
--
-- This migration REFUSES to run while any chunk still holds an embedding. A 1024-dim vector cannot be
-- re-projected to 1536 dims: there is no correct conversion, only a padding that would leave an index
-- full of vectors that no longer mean anything while every row still looks embedded. The only correct
-- path is to clear the old vectors and re-embed with the new embedder, which `python -m bioagents reembed
-- --yes` does in one step (clear, migrate, re-embed in batches), not something a schema migration should
-- do silently.

DO $$
DECLARE n BIGINT;
BEGIN
  SELECT count(*) INTO n FROM chunks WHERE embedding IS NOT NULL;
  IF n > 0 THEN
    RAISE EXCEPTION 'migration 0010 refuses to run: % chunk row(s) still hold an embedding', n
      USING HINT = 'a stored 1024-dim vector cannot be re-projected to 1536 dims; clear those embeddings '
                   'and re-embed with the OpenAI embedder (python -m bioagents reembed --yes), then re-run';
  END IF;
END $$;

-- The HNSW index is built for the old dimension, so it is dropped and rebuilt rather than altered.
DROP INDEX chunks_embedding_hnsw;

ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(1536);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
