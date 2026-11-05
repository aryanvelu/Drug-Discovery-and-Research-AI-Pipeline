-- Wave 7: embeddings move from OpenAI text-embedding-3-large (shortened to 1536) to the local
-- BAAI/bge-large-en-v1.5, which produces 1024 dims. The column and its index must follow, because
-- pgvector fixes the dimension in the column type.
--
-- This migration REFUSES to run while any chunk still holds an embedding. A 1536-dim vector cannot be
-- re-projected to 1024 dims: there is no correct conversion, only a lossy one that would leave an index
-- full of vectors that no longer mean anything while every row still looks embedded. The only safe path
-- is to clear the old vectors and re-embed with the new embedder, which is a deliberate owner action
-- (set embedding = NULL for the affected rows, then re-run the ingest embed step), not something a
-- schema migration should do silently.

DO $$
DECLARE n BIGINT;
BEGIN
  SELECT count(*) INTO n FROM chunks WHERE embedding IS NOT NULL;
  IF n > 0 THEN
    RAISE EXCEPTION 'migration 0005 refuses to run: % chunk row(s) still hold an embedding', n
      USING HINT = 'a stored 1536-dim vector cannot be re-projected to 1024 dims; clear those embeddings '
                   'and re-embed with the local embedder (bioagents.retrieval.local_embedder), then re-run';
  END IF;
END $$;

-- The HNSW index is built for the old dimension, so it is dropped and rebuilt rather than altered.
DROP INDEX chunks_embedding_hnsw;

ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(1024);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
