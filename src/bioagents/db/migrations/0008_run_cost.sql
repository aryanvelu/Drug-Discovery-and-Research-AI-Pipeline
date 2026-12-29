-- Per-run cost accounting. The estimated spend of a run existed only in memory, on
-- OrchestratorReport.cost_usd, and its token counts only inside the untyped run_steps.meta JSONB, so no
-- query could answer "what did this run cost" or "what has this caller spent" once the process exited.
-- A hosted API needs those as columns on `runs`.
--
-- Additive only: five NULLable columns, no drop, no type change, no backfill. Historical rows keep NULL
-- rather than an invented number -- a zero would read as "this run was free", which is not what we know.
-- NUMERIC(12,6) holds up to $999,999.999999 at the sub-cent precision the estimate is reported in (floats
-- would re-round every sum); token counts are BIGINT because a 1M-token context fills an INT quickly over
-- a long run. IF NOT EXISTS keeps a re-run harmless, as the runner's own bookkeeping table does.
--
-- This migration only makes room: the code that writes these columns comes with the ticket that fills them.

ALTER TABLE runs ADD COLUMN IF NOT EXISTS cost_usd           NUMERIC(12,6);
ALTER TABLE runs ADD COLUMN IF NOT EXISTS input_tokens       BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS output_tokens      BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS cache_read_tokens  BIGINT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS cache_write_tokens BIGINT;
