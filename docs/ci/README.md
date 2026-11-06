# CI workflow, waiting to be installed

`tests.yml` in this directory is the GitHub Actions workflow for this repo. It is here, and not in
`.github/workflows/`, for one reason: **GitHub refuses to accept workflow files over an OAuth
credential that lacks the `workflow` scope.**

```
! [remote rejected] main -> main (refusing to allow an OAuth App to create or update
  workflow `.github/workflows/tests.yml` without `workflow` scope)
```

That rejection blocks the *whole push*, not just the one file, so a workflow commit sitting in shared
history stops every later push too. Keeping the file here means the content is on GitHub and reviewable
while the scope is missing.

## To install it

Either grant the scope and move the file:

```sh
gh auth refresh -h github.com -s workflow
git mv docs/ci/tests.yml .github/workflows/tests.yml
git rm docs/ci/README.md
git commit -m "Install the CI workflow"
git push
```

…or paste the contents into GitHub's web editor at `.github/workflows/tests.yml`, which needs no scope.

## What it does, and what a green badge does not mean

It runs the mocked suite on every push and pull request, because two Claude Code sessions build in this
repo at once and a red `main` can otherwise sit unnoticed between them — which has happened.

Verified in the exact configuration the workflow runs, 2026-11-05:

| configuration | result |
|---|---|
| `RUN_DB_TESTS=1` (laptop) | 10,219 passed, 3 skipped |
| without `RUN_DB_TESTS` (what CI does) | 9,943 passed, 279 skipped |

So **276 database tests, including every migration test, do not run in CI.** A green badge here means
the mocked suite passes, not that the database layer was exercised. Run the full suite in the main
checkout before trusting a release.
