-- Whose run this is. Until now a run recorded only the API key that asked for it, in
-- `config->>'api_caller'`, and one key stood for a whole deployment: every run the web UI started was
-- attributed to "vercel-ui", so two researchers sharing that UI could each read the other's runs. With
-- real accounts the owner is a person, and `runs.user_id` is that person's Clerk user id (`user_2abc...`,
-- the token's `sub` claim) -- an opaque identifier, not an email and not a name.
--
-- Additive, like 0008: one NULLable column, no drop, no type change, no backfill. A historical row keeps
-- NULL, which is the truth about it -- nobody knows which person started a run made before accounts
-- existed, and inventing an owner would be worse than admitting there isn't one. A NULL row belongs to
-- the API key in `config->>'api_caller'` and is read back the way it always was.
--
-- Idempotent, like 0009 and 0011: re-applying it changes nothing. CREATE POLICY has no IF NOT EXISTS, so
-- the two policies are created inside a DO block that checks pg_policies first -- the same shape 0009
-- uses for its trigger.

ALTER TABLE runs ADD COLUMN IF NOT EXISTS user_id TEXT;

-- Every query on this column is "the runs of one person", and the rows with no person are the majority
-- of the history, so the index is partial: it holds only the rows it can answer about.
CREATE INDEX IF NOT EXISTS runs_user_id ON runs (user_id) WHERE user_id IS NOT NULL;

-- ---------------------------------------------------------------------------------------------------
-- Row-level security: the database's own answer to "may this connection see this run".
--
-- `api.read_run` already scopes its SELECT to the caller, and that is the control a request actually
-- passes through. This is the floor under it: a query that forgets the scope -- a later endpoint, an
-- export job, a psql session opened to debug something -- returns no other person's rows rather than all
-- of them. A missing WHERE clause becomes an empty result instead of a leak.
--
-- How it is switched on. A connection that has not said who it is acting for sees everything, exactly as
-- before; one that sets `bioagents.user_id` sees only that person's runs:
--
--     SET LOCAL bioagents.user_id = 'user_2abc...';   -- inside the reading transaction
--
-- SET LOCAL, so the setting dies with the transaction and cannot leak onto the next borrower of a pooled
-- connection. The service's own writers (the runner creating and finishing a row, the cost accounting in
-- migration 0008) never set it, so they are unaffected.
--
-- FORCE, so the table's owner obeys the policies too -- without it the role that owns `runs` bypasses
-- them, and on a single-role deployment that is every connection. **A superuser still bypasses RLS
-- regardless**, which is a Postgres rule and not something a policy can change: on a local Docker
-- Postgres the `postgres` superuser sees every row whatever is set here. Managed Postgres (Neon) gives
-- the application a non-superuser role, which is where this takes effect.
--
-- `run_steps` has no policy of its own. It is only ever read by run id, and a run id is only obtained
-- from a `runs` row this connection was allowed to see.

ALTER TABLE runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE runs FORCE ROW LEVEL SECURITY;

DO $$
BEGIN
  -- The service's own access: full, and only while no person has been named. Policies are permissive
  -- and OR'd together, so this one is what keeps every existing query and write working untouched.
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = current_schema() AND tablename = 'runs'
      AND policyname = 'runs_service_access'
  ) THEN
    CREATE POLICY runs_service_access ON runs
      FOR ALL
      USING      (coalesce(current_setting('bioagents.user_id', true), '') = '')
      WITH CHECK (coalesce(current_setting('bioagents.user_id', true), '') = '');
  END IF;

  -- A named person's access: their own runs, read only. `user_id IS NOT NULL` is not redundant --
  -- without it a row with no owner would match an empty setting, and the setting is only ever empty
  -- when the policy above has already granted everything.
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = current_schema() AND tablename = 'runs'
      AND policyname = 'runs_own_rows'
  ) THEN
    CREATE POLICY runs_own_rows ON runs
      FOR SELECT
      USING (user_id IS NOT NULL AND user_id = current_setting('bioagents.user_id', true));
  END IF;
END $$;
