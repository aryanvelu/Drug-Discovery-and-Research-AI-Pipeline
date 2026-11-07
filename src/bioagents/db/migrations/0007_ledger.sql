-- Agent 19's evidence ledger (contract 19.3). Every verified claim or computation a specialist returns
-- during one report run becomes a row here, and the report may cite only rows that code has verified.
--
-- Append-only, as 0002/0003 make the dossier: no DELETE, no TRUNCATE, and no UPDATE except one, the
-- verification step, which may set `verified` and `verification` exactly once, from the state every row
-- is inserted in (verified false, verification null). A row is therefore inserted unverified, and a
-- failed check is recorded too (verified stays false, the reason goes in `verification`) and is final.
-- run_id references runs without ON DELETE: a run that holds ledger rows cannot be deleted.

CREATE TABLE ledger_entries (
  id            BIGSERIAL PRIMARY KEY,
  run_id        UUID NOT NULL REFERENCES runs(id),
  kind          TEXT NOT NULL CHECK (kind IN ('chunk_ref','computation','metadata','critique')),
  source_ref    TEXT NOT NULL,
  claim_text    TEXT NOT NULL,
  quote         TEXT NULL,
  evidence_tier TEXT NOT NULL CHECK (evidence_tier IN ('literature','database','computational_prediction')),
  produced_by   TEXT NOT NULL,
  verified      BOOLEAN NOT NULL DEFAULT FALSE,
  verification  TEXT NULL,
  parent_ids    BIGINT[] NOT NULL DEFAULT '{}',
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ledger_entries_run_id ON ledger_entries (run_id);

CREATE FUNCTION ledger_entries_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    RAISE EXCEPTION 'ledger_entries is append-only';
  END IF;
  IF TG_OP = 'INSERT' THEN
    IF NEW.verified OR NEW.verification IS NOT NULL THEN
      RAISE EXCEPTION 'a ledger entry is inserted unverified; verification is set afterwards, once';
    END IF;
    RETURN NEW;
  END IF;
  -- UPDATE: only the one-time verification step.
  IF OLD.verified OR OLD.verification IS NOT NULL THEN
    RAISE EXCEPTION 'ledger entry % already has its verification; ledger_entries is append-only', OLD.id;
  END IF;
  -- [[:space:]] covers tabs and newlines too; btrim alone strips only spaces.
  IF NEW.verification IS NULL OR NEW.verification ~ '^[[:space:]]*$' THEN
    RAISE EXCEPTION 'verifying a ledger entry must record the check in verification';
  END IF;
  IF (NEW.id, NEW.run_id, NEW.kind, NEW.source_ref, NEW.claim_text, NEW.quote, NEW.evidence_tier,
      NEW.produced_by, NEW.parent_ids, NEW.created_at)
     IS DISTINCT FROM
     (OLD.id, OLD.run_id, OLD.kind, OLD.source_ref, OLD.claim_text, OLD.quote, OLD.evidence_tier,
      OLD.produced_by, OLD.parent_ids, OLD.created_at) THEN
    RAISE EXCEPTION 'only verified and verification may change on a ledger entry';
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER ledger_entries_append_only BEFORE INSERT OR UPDATE OR DELETE ON ledger_entries
  FOR EACH ROW EXECUTE FUNCTION ledger_entries_guard();
CREATE TRIGGER ledger_entries_no_truncate BEFORE TRUNCATE ON ledger_entries
  FOR EACH STATEMENT EXECUTE FUNCTION forbid_change();
