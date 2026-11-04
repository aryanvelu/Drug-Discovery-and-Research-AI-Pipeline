"""Two defects these tests found in pieces 6.1. Minimal reproductions, left failing on purpose.

Neither was fixed here (test-writers do not edit `src/`). Both are about a result telling the model
something that is not true about the source or about itself.

1. `target_bioactivity` reports `rows_listed` before the output fitter trims `rows`, so a large result says
   `rows_listed: 60` next to a list of 16. The `rows_truncated` flag is there, but the count itself is
   wrong, and a count is exactly what a model reads to decide whether it has seen everything.

2. `resolve_compound` turns an **ambiguous or failed** PubChem cross-check into the statement "PubChem lists
   no record for this InChIKey", with `pubchem.cids: []` and `pubchem.inchikey: null`. In the HTTP-500 case
   that is a failure to read a source reported as an absence of data, which contract 16.0 forbids
   ("Not found in this source is never ... no evidence"); in the ambiguous case PubChem returned *two*
   structures, which is a disagreement worth seeing, not an empty answer.
"""
from __future__ import annotations

import httpx
import pytest

from bioagents.llm.retry import RetryPolicy
from tests.compounds.helpers import (
    ASPIRIN_CID,
    ASPIRIN_DOC,
    ASPIRIN_INCHIKEY,
    OTHER_CID,
    OTHER_INCHIKEY,
    OTHER_SMILES,
    SNCA_TARGET,
    activity_handler,
    big_activity_rows,
    chembl_routes,
    pubchem_cid_payload,
    pubchem_property_payload,
    pubchem_row,
)
from tests.genomics.helpers import json_response


def test_rows_listed_must_match_the_rows_that_survived_the_budget(compound_registry, ctx):
    """DEFECT 1. `rows_listed` is computed before `_fit` pops rows, so it over-reports what was returned.

    Smallest fix: set `rows_listed` from the fitted output (or drop the field and let the model count the
    list), in `make_target_bioactivity_tool` / `_fit` in `src/bioagents/compounds/tools.py`.
    """
    docs = big_activity_rows(2_000, censored_every=500, flagged_every=700, pad=300)
    registry, _ = compound_registry(chembl_routes(activities=activity_handler(docs)))

    data = registry.execute("target_bioactivity", {"target_chembl_id": SNCA_TARGET}, ctx).data

    assert data["rows_truncated"] is True
    assert data["rows_listed"] == len(data["rows"])


def test_an_ambiguous_pubchem_cross_check_is_not_reported_as_no_record(compound_registry, ctx):
    """DEFECT 2a. PubChem returned two structures for the InChIKey; the result says it listed none."""
    registry, _ = compound_registry(
        chembl_routes(
            molecules=[ASPIRIN_DOC],
            pubchem_cids=json_response(pubchem_cid_payload(ASPIRIN_CID, OTHER_CID)),
            pubchem_properties=json_response(
                pubchem_property_payload(
                    pubchem_row(),
                    pubchem_row(cid=OTHER_CID, inchikey=OTHER_INCHIKEY, smiles=OTHER_SMILES),
                )
            ),
        )
    )
    data = registry.execute("resolve_compound", {"text": "aspirin"}, ctx).data

    assert data["compound"]["inchikey"] == ASPIRIN_INCHIKEY  # this part is right: nothing was merged
    assert not any("PubChem lists no record" in statement for statement in data["statements"])


def test_a_failed_pubchem_cross_check_is_not_reported_as_no_record(compound_registry, ctx):
    """DEFECT 2b. PubChem answered HTTP 500 three times; the result says it lists no record.

    Smallest fix: in `make_resolve_compound_tool` (`src/bioagents/compounds/tools.py`), carry why the
    cross-check did not happen - `ambiguous` or `unavailable` - and pass it to `inchikey_agreement`, so a
    failure is worded as a failure instead of as an absence.
    """
    registry, _ = compound_registry(
        chembl_routes(molecules=[ASPIRIN_DOC], pubchem_cids=httpx.Response(500)),
        retry=RetryPolicy(max_attempts=2),
    )
    data = registry.execute("resolve_compound", {"text": "aspirin"}, ctx).data
    joined = " ".join(data["statements"])

    assert data["compound"]["inchikey"] == ASPIRIN_INCHIKEY
    assert "PubChem lists no record" not in joined
    assert "could not be read" in joined or "unavailable" in joined or "failed" in joined
