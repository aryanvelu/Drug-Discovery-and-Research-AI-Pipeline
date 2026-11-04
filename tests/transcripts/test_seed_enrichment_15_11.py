"""miRNA seed-family enrichment, written to contract 15.11 (not to the 15.4 code it replaces).

15.11: test seed FAMILIES (miRNAs sharing nt 2-8 collapsed, member names reported); expected count and p from a
null fitted to the shuffles (Poisson(m) if v <= m, else a negative binomial with that mean and variance),
p = P(X >= observed), reported as "model-based", with the empirical p = (k+1)/(N+1) beside it; shuffles from
`Settings.mirna_shuffles` (default 1,000), seeded; BH across families; enriched = q < mirna_fdr; families with
observed 0 are not tested; wording "predicted seed matches, enriched over composition-matched shuffled sequence".
Required: 6 x 8mer for one family in a 3 kb background comes out enriched, and an unplanted shuffle does not.

The rewrite's field names were not fixed by the contract, so rows are read through small accessors that accept
the obvious spellings (`families`/`results`, `members`/`member_names`, `p_model`/`model_p`/..., `q_bh`/`q`).
These tests are expected to fail until the 15.11 rewrite lands.
"""
from __future__ import annotations

import random
from typing import Any

import pytest

from bioagents.config import Settings
from bioagents.transcripts import mirna as mirna_module
from bioagents.transcripts.fold import dinucleotide_shuffle
from bioagents.transcripts.mirna import seed_enrichment, site_kmers
from tests.transcripts.mirna_helpers import LET7A, MIR1, MIR15A, MIR16, MIR124, REAL, synthetic_mirnas

FDR = 0.05
N_SHUFFLES = 1000


# ------------------------------------------------------------------------------ accessors (rewrite names open)


def _rows(result: Any) -> list[dict[str, Any]]:
    for attr in ("families", "results", "rows"):
        value = getattr(result, attr, None)
        if value is not None:
            return [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in value]
    raise AssertionError(f"no family rows on {type(result).__name__}")


def _get(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in row:
            return row[name]
    raise AssertionError(f"none of {names} in row keys {sorted(row)}")


def members(row):
    return _get(row, "members", "member_names", "mirnas", "member_mirnas")


def observed(row):
    return _get(row, "observed_total", "observed")


def expected(row):
    return _get(row, "expected_total", "expected", "expected_mean")


def p_model(row):
    return _get(row, "p_model", "model_p", "model_based_p", "p_model_based", "p_value", "p_fitted")


def p_empirical(row):
    return _get(row, "empirical_p", "p_empirical")


def q_value(row):
    return _get(row, "q_bh", "q", "q_value")


def scored_rows(result) -> list[dict[str, Any]]:
    """Families with observed > 0: the only ones 15.11 tests."""
    return [r for r in _rows(result) if observed(r) > 0]


def family_of(result, name: str) -> dict[str, Any]:
    hits = [r for r in _rows(result) if name in members(r)]
    assert len(hits) == 1, f"{name} in {len(hits)} family rows"
    return hits[0]


# ------------------------------------------------------------------------------ fixtures


def background_3kb(seed: int = 2026) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(3000))


def plant(seq: str, site: str, copies: int) -> str:
    step = len(seq) // (copies + 1)
    out = seq
    for i in range(1, copies + 1):
        at = i * step
        out = out[:at] + site + out[at + len(site):]
    return out


def planted_utr() -> str:
    eight = site_kmers(MIR15A.sequence)[0]  # TGCTGCTA for seed AGCAGCA
    return plant(background_3kb(), eight, 6)


def run(utr3: str, mirnas=REAL, *, n_shuffles: int = N_SHUFFLES, seed: int = 0, fdr: float = FDR):
    return seed_enrichment(utr3, mirnas, n_shuffles=n_shuffles, seed=seed, fdr=fdr, mirbase_release="23.1")


@pytest.fixture(scope="module")
def planted():
    return run(planted_utr())


@pytest.fixture(scope="module")
def unplanted():
    return run(dinucleotide_shuffle(planted_utr(), random.Random(123)))


# ------------------------------------------------------------------------------ required fixtures (15.11)


def test_the_planted_family_is_enriched(planted):
    row = family_of(planted, MIR15A.name)
    assert observed(row) >= 6
    assert row["enriched"] is True
    assert q_value(row) < FDR
    # the fitted null can go below the 1/(N+1) empirical floor; that is the point of 15.11
    assert p_model(row) < 1.0 / (N_SHUFFLES + 1)
    assert p_model(row) < p_empirical(row)


def test_an_unplanted_shuffle_is_not_enriched(unplanted):
    assert all(r["enriched"] is False for r in _rows(unplanted)), [
        (members(r), observed(r), q_value(r)) for r in _rows(unplanted) if r["enriched"]
    ]


def test_unplanted_families_in_the_planted_utr_are_not_enriched(planted):
    for row in _rows(planted):
        if MIR15A.name not in members(row):
            assert row["enriched"] is False, (members(row), observed(row), q_value(row))


# ------------------------------------------------------------------------------ families


def test_mirnas_sharing_a_seed_are_one_family_with_both_member_names(planted):
    row = family_of(planted, MIR15A.name)
    assert set(members(row)) >= {MIR15A.name, MIR16.name}
    assert row is not None and family_of(planted, MIR16.name) == row
    names = [n for r in _rows(planted) for n in members(r)]
    assert len(names) == len(set(names))  # each miRNA in exactly one family


def test_the_family_seed_is_nt_2_to_8():
    result = run(planted_utr(), [MIR15A, MIR16])
    rows = _rows(result)
    assert len(rows) == 1
    seed = _get(rows[0], "seed")
    assert seed.replace("T", "U") == MIR15A.sequence[1:8] == "AGCAGCA"


def test_families_with_observed_zero_are_not_tested():
    # A 3' UTR that holds only the miR-15 family's site: let-7, miR-1 and miR-124 have no site at all.
    utr = "A" * 40 + site_kmers(MIR15A.sequence)[0] + "A" * 40
    result = run(utr, REAL, n_shuffles=50)
    for row in _rows(result):
        if observed(row) == 0:
            # untested: no q from BH (absent or None) and never enriched
            assert row.get("q_bh", row.get("q", row.get("q_value"))) is None, row
            assert row["enriched"] is False
    n_tested = getattr(result, "n_families_tested", None)
    if n_tested is not None:
        assert n_tested == len(scored_rows(result)) == 1


def test_bh_is_across_tested_families(planted):
    from statsmodels.stats.multitest import multipletests

    rows = scored_rows(planted)
    assert rows
    q = multipletests([p_model(r) for r in rows], method="fdr_bh")[1]
    for row, expected_q in zip(rows, q):
        assert q_value(row) == pytest.approx(float(expected_q), rel=1e-6, abs=1e-12)
        assert row["enriched"] is (q_value(row) < FDR)


# ------------------------------------------------------------------------------ the fitted null


def test_model_based_and_empirical_p_are_both_present_and_well_formed(planted):
    for row in scored_rows(planted):
        pm, pe = p_model(row), p_empirical(row)
        assert 0 < pm <= 1
        assert 0 < pe <= 1
        k_plus_one = pe * (N_SHUFFLES + 1)
        assert k_plus_one == pytest.approx(round(k_plus_one)) and 1 <= round(k_plus_one) <= N_SHUFFLES + 1


def test_m_zero_never_yields_p_zero():
    # One shuffle-rare 8mer planted for each of 30 synthetic families, two shuffles: most families are never
    # seen in a shuffle (m = 0) although observed >= 1. Poisson(0) would give P(X >= 1) = 0.
    mirnas = synthetic_mirnas(30, seed=5)
    utr = background_3kb(7)
    for i, m in enumerate(mirnas):
        at = 40 + i * 95
        eight = site_kmers(m.sequence)[0]
        utr = utr[:at] + eight + utr[at + 8:]
    result = run(utr, mirnas, n_shuffles=2)
    zero_m = [r for r in scored_rows(result) if expected(r) == 0]
    assert zero_m, "fixture should produce families never seen in a shuffle"
    for row in scored_rows(result):
        assert p_model(row) > 0, row
        assert p_empirical(row) >= 1 / 3
        assert q_value(row) > 0


def test_the_result_says_model_based_and_names_the_null():
    result = run(planted_utr(), [MIR15A, MIR16, LET7A], n_shuffles=200)
    dumped = str(result.model_dump()).lower()
    assert "model-based" in dumped or "model_based" in dumped
    assert "poisson" in dumped or "negative" in dumped


def test_the_statement_is_the_15_11_wording(planted):
    assert planted.statement == "predicted seed matches, enriched over composition-matched shuffled sequence"


def test_seeded_and_reproducible():
    utr = planted_utr()
    a = run(utr, [MIR15A, MIR16, LET7A, MIR1, MIR124], n_shuffles=200, seed=4)
    b = run(utr, [MIR15A, MIR16, LET7A, MIR1, MIR124], n_shuffles=200, seed=4)
    assert a == b
    assert a.seed == 4 and a.n_shuffles == 200


def test_settings_default_is_1000_shuffles():
    # The tool reading this field (not fold_shuffles) is checked in test_tools_round2.py.
    assert Settings().mirna_shuffles == 1000


def test_the_module_statement_constant_is_the_15_11_wording():
    assert "composition-matched" in mirna_module.SEED_STATEMENT
