-- Shared state for the inbound rate limiter (src/bioagents/api/ratelimit.py): the per-caller token bucket
-- and one row per agent run that is in flight. Holding these in Postgres is what lets several uvicorn
-- workers, or several machines, enforce one allowance between them instead of one allowance each.
--
-- `caller` is the API key's NAME -- the label left of the colon in BIOAGENTS_API_KEYS -- which is what
-- `auth.require_api_key` hands to the limiter and what `runs.config->>'api_caller'` already records, so a
-- slot can be read next to the runs of the same caller. The key itself never reaches this database: it is
-- compared as a SHA-256 digest inside the process and stops at the auth layer.
--
-- Idempotent, like 0009: CREATE TABLE and CREATE INDEX use IF NOT EXISTS, so a second apply is a no-op.
--
-- Mutable on purpose, unlike the dossier and the ledger: a bucket is a counter that is written on every
-- request and a slot is deleted when its run ends, so `forbid_change()` must NOT be put on these tables.
-- Nothing here is evidence and nothing here is audited; both tables can be truncated without losing a
-- fact, at the cost of handing every caller a full bucket and a clean slate of slots.

-- One row per caller. `tokens` is what is left of `BIOAGENTS_RATE_PER_MINUTE`, refilled from the time
-- since `checked_at` by the same statement that spends one, so the arithmetic is the database's and two
-- workers cannot both read the same remaining token.
CREATE TABLE IF NOT EXISTS rate_limit_buckets (
  caller     TEXT PRIMARY KEY,
  tokens     DOUBLE PRECISION NOT NULL,
  checked_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per run holding a concurrency slot. `slot_id` is issued by `start_run` and handed back to
-- `finish_run`: the agent's own run id does not exist yet at the moment the slot is taken (the runner
-- creates the `runs` row after the limiter has allowed the run), so the slot cannot be keyed on it.
--
-- `started_at` is what makes a crash survivable. A worker that dies mid-run deletes nothing, and without
-- an age its row would hold that caller's slot for ever -- the in-memory limiter never had this problem
-- because a restart cleared its counters. A row older than the run timeout is treated as abandoned:
-- `start_run` deletes it and does not count it.
CREATE TABLE IF NOT EXISTS rate_limit_run_slots (
  slot_id    UUID PRIMARY KEY,
  caller     TEXT NOT NULL,
  started_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Every query on this table is "the live slots of one caller", so the index carries the age too.
CREATE INDEX IF NOT EXISTS rate_limit_run_slots_caller
  ON rate_limit_run_slots (caller, started_at);
