-- Conversation over a finished run (contract 21.3, ticket C1). A researcher asks a follow-up about run R and
-- the answer is drawn only from what R already retrieved: its `output`, its `citations` rows and its 0007
-- ledger rows. A turn adds no evidence -- no vector search, no external fetch, no agent dispatch -- so the
-- only new thing to store is the turn itself.
--
-- Append-only, as 0002/0003 make the dossier and 0007 makes the ledger: no UPDATE, no DELETE, no TRUNCATE,
-- not even the one-time exception 0007 allows. A turn is the audit record of an answered question; editing it
-- would let a later turn silently contradict an audited one. `forbid_change()` is the function migration 0002
-- already defines for exactly this, reused rather than written again.
--
-- run_id references runs without ON DELETE, like `ledger_entries`: a run that has been talked about cannot be
-- deleted out from under its conversation.
--
-- Idempotent, unlike 0007: a second apply is a no-op. CREATE TABLE / CREATE INDEX use IF NOT EXISTS, and the
-- trigger is created only when pg_trigger does not already hold it (there is no ADD COLUMN here -- the table is
-- new -- but every statement in the file can run twice without failing or changing anything).
--
-- NULL columns mean "not known", never zero, the same rule 0008 states: a turn that was refused before any
-- model call was sent has no model and no usage, and a zero cost would read as "this turn was free" when the
-- truth is that no call was made. NUMERIC(12,6) matches `runs.cost_usd`; token counts are BIGINT.

CREATE TABLE IF NOT EXISTS conversation_turns (
  id                 BIGSERIAL PRIMARY KEY,
  run_id             UUID NOT NULL REFERENCES runs(id),
  turn_index         INT NOT NULL CHECK (turn_index >= 0),
  question           TEXT NOT NULL,
  answer             TEXT NOT NULL,
  -- 'answered': the answer is cited and every cited chunk id was retrieved by the run.
  -- 'refused':  the run does not hold the evidence (or a cap stopped the turn); the answer is the refusal text.
  -- 'failed':   a check or the call itself failed; the answer is the reason, and nothing is presented as fact.
  status             TEXT NOT NULL CHECK (status IN ('answered','refused','failed')),
  refusal_reason     TEXT NULL,
  -- What the answer cited. The three kinds are kept apart because code checks each against a different set:
  -- chunk ids against the chunks the run retrieved, document ids against the document records it cited, and
  -- ledger ids against the verified 0007 rows of this run -- all three through the existing citation guard,
  -- unchanged. A run whose evidence is a curated database (agents 11-14) retrieves no chunk at all, and a
  -- publication year is a document fact rather than a quote, so a chunk-only record would leave both kinds of
  -- answer uncitable and therefore refused.
  cited_chunk_ids    BIGINT[] NOT NULL DEFAULT '{}',
  cited_document_ids BIGINT[] NOT NULL DEFAULT '{}',
  cited_ledger_ids   BIGINT[] NOT NULL DEFAULT '{}',
  model              TEXT NULL,
  input_tokens       BIGINT NULL,
  output_tokens      BIGINT NULL,
  cache_read_tokens  BIGINT NULL,
  cache_write_tokens BIGINT NULL,
  cost_usd           NUMERIC(12,6) NULL,
  created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  -- One conversation per run, numbered from 0: the turn count is what `chat_max_turns` caps, and two writers
  -- racing for the same index lose one insert here instead of producing two turn 3s.
  CONSTRAINT conversation_turns_run_turn UNIQUE (run_id, turn_index),
  -- An answered turn says something, and says where it got it from.
  CONSTRAINT conversation_turns_answered_is_cited CHECK (
    status <> 'answered'
    OR cardinality(cited_chunk_ids) + cardinality(cited_document_ids) + cardinality(cited_ledger_ids) > 0
  )
);
CREATE INDEX IF NOT EXISTS conversation_turns_run_id ON conversation_turns (run_id);

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_trigger
    WHERE tgname = 'conversation_turns_append_only'
      AND tgrelid = 'conversation_turns'::regclass
  ) THEN
    CREATE TRIGGER conversation_turns_append_only
      BEFORE UPDATE OR DELETE OR TRUNCATE ON conversation_turns
      FOR EACH STATEMENT EXECUTE FUNCTION forbid_change();
  END IF;
END $$;
