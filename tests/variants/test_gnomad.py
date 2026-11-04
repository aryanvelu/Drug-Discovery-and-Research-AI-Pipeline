"""gnomAD r4: Wilson intervals, absence wording, NotQueryable and request spacing (contract 15.1, 15.8).

The 15.1 gnomAD fixture (21-25891796-C-T, rs63750066) is a DIFFERENT variant from APP V717I and is only
used under its own name. Counts attached to V717I here are synthetic.
"""
from __future__ import annotations

import json
import re
import threading

import httpx
import pytest

from bioagents.config import Settings
from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.variants import (
    NotQueryable,
    gnomad_http_client,
    make_variant_tools,
    population_frequency,
    variant_http_client,
    wilson_interval,
)
from bioagents.variants.gnomad import GNOMAD_API_URL

from . import payloads as p
from .conftest import GNOMAD, FakeTime, Script, VariantApi, json_response, status

Z = 1.959963984540054
Z2 = Z * Z


# =========================================================================== Wilson interval, by hand


def test_wilson_zero_successes():
    # p = 0: centre = half = (z^2/2n)/(1+z^2/n), so the interval is [0, z^2/(n+z^2)].
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0.0, abs=1e-12)
    assert high == pytest.approx(Z2 / (10 + Z2), rel=1e-12)
    assert high == pytest.approx(0.277532, abs=1e-6)


def test_wilson_all_successes():
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(10 / (10 + Z2), rel=1e-12)
    assert low == pytest.approx(0.722468, abs=1e-6)
    assert high == pytest.approx(1.0, abs=1e-12)
    assert high <= 1.0


def test_wilson_half():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.236594, abs=1e-6)
    assert high == pytest.approx(0.763406, abs=1e-6)


def test_wilson_zero_in_a_large_sample():
    low, high = wilson_interval(0, 1_461_846)
    assert low == pytest.approx(0.0, abs=1e-15)
    assert high == pytest.approx(Z2 / (1_461_846 + Z2), rel=1e-9)


@pytest.mark.parametrize("ac, an", [(0, 0), (1, 0), (-1, 10), (11, 10)])
def test_wilson_rejects_impossible_counts(ac, an):
    with pytest.raises(ValueError):
        wilson_interval(ac, an)


# =========================================================================== lookups


def _nearby_variant():
    """The contract's gnomAD fixture: a nearby variant, NOT V717I."""
    return p.agreed_variant(gnomad_id=p.NEARBY_GNOMAD_ID, hgvs_g="NC_000021.9:g.25891796C>T")


def test_contract_fixture_counts_and_intervals(env):
    ex_ac, ex_an = p.NEARBY_EXOME
    ge_ac, ge_an = p.NEARBY_GENOME
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = p.gnomad_variant(
        p.NEARBY_GNOMAD_ID, rsids=[p.NEARBY_RSID],
        exome=p.gnomad_block(ex_ac, ex_an, faf95=0.00029574), genome=p.gnomad_block(ge_ac, ge_an),
    )
    freq = population_frequency(env.gnomad_http, _nearby_variant())
    assert freq.gnomad_id == p.NEARBY_GNOMAD_ID
    assert freq.dataset == "gnomad_r4"
    assert (freq.exome.ac, freq.exome.an) == (63, 1_461_846)
    assert freq.exome.af == pytest.approx(63 / 1_461_846)
    low, high = freq.exome.af_ci95
    assert low < freq.exome.af < high
    assert (low, high) == pytest.approx(wilson_interval(63, 1_461_846))
    assert (freq.genome.ac, freq.genome.an) == (10, 152_300)
    assert freq.faf95_max == pytest.approx(0.00029574)
    assert "gnomAD" in freq.release


def test_query_is_a_graphql_post_for_gnomad_r4(env):
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = p.gnomad_variant(p.NEARBY_GNOMAD_ID, exome=p.gnomad_block(1, 10), genome=None)
    population_frequency(env.gnomad_http, _nearby_variant())
    (request,) = env.api.on(GNOMAD)
    assert request.method == "POST"
    assert str(request.url) == GNOMAD_API_URL
    body = json.loads(request.content)
    assert body["variables"] == {"variantId": p.NEARBY_GNOMAD_ID}
    assert "gnomad_r4" in body["query"]


def test_ancestry_drops_sex_splits_and_keeps_groups(env):
    pops = [{"id": "nfe", "ac": 1, "an": 100, "homozygote_count": 0},
            {"id": "XX", "ac": 1, "an": 50, "homozygote_count": 0},
            {"id": "nfe_XY", "ac": 0, "an": 50, "homozygote_count": 0},
            {"id": "afr", "ac": 0, "an": 0, "homozygote_count": 0}]
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = p.gnomad_variant(
        p.NEARBY_GNOMAD_ID, exome=p.gnomad_block(1, 100, populations=pops), genome=None)
    freq = population_frequency(env.gnomad_http, _nearby_variant())
    assert [a.group for a in freq.ancestry] == ["nfe", "afr"]
    assert freq.ancestry[1].af is None  # an = 0: no frequency, never 0.0


def test_a_block_with_no_called_alleles_is_absent_not_zero(env):
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = p.gnomad_variant(
        p.NEARBY_GNOMAD_ID, exome=p.gnomad_block(0, 0), genome=p.gnomad_block(3, 2))
    freq = population_frequency(env.gnomad_http, _nearby_variant())
    assert freq.exome is None and freq.genome is None


def test_not_found_returns_none(env):
    assert population_frequency(env.gnomad_http, _nearby_variant()) is None


def test_other_graphql_errors_are_errors_not_not_found(env):
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = {"errors": [{"message": "Variant not found"}, {"message": "Internal"}],
                                          "data": {"variant": None}}
    with pytest.raises(ValueError):
        population_frequency(env.gnomad_http, _nearby_variant())


@pytest.mark.parametrize("gnomad_id", [None, "", "chr21-25891784-C-T", "MT-3243-A-G", "21-25891784-C",
                                       "21_25891784_C_T", "21-0-C-T"])
def test_no_usable_gnomad_id_is_not_queryable_and_sends_nothing(env, gnomad_id):
    with pytest.raises(NotQueryable) as info:
        population_frequency(env.gnomad_http, p.agreed_variant(gnomad_id=gnomad_id))
    assert "not the same as not observed" in info.value.message
    assert env.api.on(GNOMAD) == []


def test_population_frequency_refuses_the_shared_client(env):
    with pytest.raises(TypeError):
        population_frequency(env.http, p.agreed_variant())
    assert env.api.on(GNOMAD) == []


def test_gnomad_client_reaches_only_gnomad(env):
    with pytest.raises(ValueError):
        env.gnomad_http.post_json("https://rest.ensembl.org/api", {"query": "x"})
    with pytest.raises(ValueError):
        env.gnomad_http.post_json("http://gnomad.broadinstitute.org/api", {"query": "x"})


def test_retry_after_on_a_429_is_honoured(env):
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = Script(
        status(429, {"errors": [{"message": "rate"}]}, {"retry-after": "9"}),
        p.gnomad_variant(p.NEARBY_GNOMAD_ID, exome=p.gnomad_block(1, 10), genome=None),
    )
    freq = population_frequency(env.gnomad_http, _nearby_variant())
    assert freq is not None
    assert any(s >= 9 for s in env.gnomad_time.sleeps)


# =========================================================================== tool wording


def test_tool_absence_is_worded_not_observed_never_benign(env):
    env.api.seed_v717i()
    env.api.gnomad.clear()
    _result, out = env.run("get_population_frequency", {"variant": p.V717I_C})
    assert out["status"] == "not_found"
    assert out["observed"] is False
    assert out["message"] == "Not observed in gnomAD r4."
    text = json.dumps(out).lower()
    assert "benign" not in text
    assert "harmless" not in text.replace("not the same as harmless", "")
    # "absent" may appear only to say not-observed is NOT the same as absent.
    assert re.sub(r"not the same as absent", "", text).count("absent") == 0
    assert any("not observed in gnomAD r4" in s for s in out["statements"])


def test_tool_observed_variant_carries_interval_context_and_threshold(env):
    env.api.seed_v717i()
    _result, out = env.run("get_population_frequency", {"variant": p.V717I_C})
    assert out["status"] == "ok"
    assert out["exome"]["ac"] == 2 and out["exome"]["an"] == 1_000_000  # synthetic V717I counts
    assert "Wilson 95% CI" in out["statements"][0]
    assert any("never grounds for exclusion" in s for s in out["statements"])
    assert out["common_af_threshold"] == env.settings.variant_common_af
    assert out["provenance"]["release"].startswith("gnomAD")
    assert out["licence"].startswith("gnomad:") and "CC0" in out["licence"]


def test_tool_not_queryable_is_distinct_from_not_found(env):
    env.api.seed_v717i()
    doc = p.clingen_v717i()
    doc["externalRecords"]["gnomAD_4"] = []
    env.api.clingen[p.V717I_C] = doc
    env.api.vv[p.V717I_C] = p.vv_doc(p.V717I_G, p.V717I_C, vcf=None)
    _result, out = env.run("get_population_frequency", {"variant": p.V717I_C})
    assert out["status"] == "refused"
    assert out["refusal_kind"] == "not_queryable"
    assert out["status"] != "not_found"
    assert env.api.on(GNOMAD) == []


# =========================================================================== spacing


def test_sequential_requests_are_spaced_by_settings(env):
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = p.gnomad_variant(p.NEARBY_GNOMAD_ID, exome=p.gnomad_block(1, 10), genome=None)
    for _ in range(3):
        population_frequency(env.gnomad_http, _nearby_variant())
    times = env.api.gnomad_post_times
    assert len(times) == 3
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(g >= env.settings.gnomad_min_interval_s - 1e-9 for g in gaps), gaps


def test_concurrent_direct_calls_are_spaced(env):
    env.api.gnomad[p.NEARBY_GNOMAD_ID] = p.gnomad_variant(p.NEARBY_GNOMAD_ID, exome=p.gnomad_block(1, 10), genome=None)
    errors: list[BaseException] = []

    def call() -> None:
        try:
            population_frequency(env.gnomad_http, _nearby_variant())
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=call) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors
    times = sorted(env.api.gnomad_post_times)
    assert len(times) == 6
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(g >= 6.5 - 1e-9 for g in gaps), gaps


def test_concurrent_tool_calls_queue_on_the_gnomad_client(make_env):
    api = VariantApi().seed_v717i()
    env = make_env(api)
    results: list = []
    lock = threading.Lock()

    def call() -> None:
        outcome = env.registry.execute("get_population_frequency", {"variant": p.V717I_C}, env.ctx)
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(results) == 4 and all(r.ok for r in results), [r.content[:200] for r in results]
    times = sorted(api.gnomad_post_times)
    assert len(times) == 4
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(g >= env.settings.gnomad_min_interval_s - 1e-9 for g in gaps), gaps


def _clients(settings: Settings, min_interval_s: float | None = None):
    transport = httpx.MockTransport(lambda r: json_response({}))
    fake = FakeTime()
    http = variant_http_client(settings, transport=transport, sleep=fake.sleep, clock=fake.clock)
    gnomad = gnomad_http_client(settings, transport=transport, sleep=fake.sleep, clock=fake.clock)
    if min_interval_s is not None:
        gnomad.min_interval_s = min_interval_s
    return http, gnomad


def test_make_variant_tools_rejects_a_gnomad_client_spaced_below_settings():
    settings = Settings()
    http, gnomad = _clients(settings, min_interval_s=1.0)
    with pytest.raises(ValueError):
        make_variant_tools(http, gnomad, settings=settings)


def test_make_variant_tools_rejects_a_client_built_for_laxer_settings():
    http, gnomad = _clients(Settings(gnomad_min_interval_s=6.5))
    with pytest.raises(ValueError):
        make_variant_tools(http, gnomad, settings=Settings(gnomad_min_interval_s=10.0))


def test_make_variant_tools_rejects_the_shared_client_as_gnomad_client():
    settings = Settings()
    http, _gnomad = _clients(settings)
    plain = GenomicsHTTPClient(None, transport=httpx.MockTransport(lambda r: json_response({})))
    with pytest.raises(TypeError):
        make_variant_tools(http, plain, settings=settings)  # type: ignore[arg-type]


def test_gnomad_factory_uses_the_settings_interval():
    _http, gnomad = _clients(Settings(gnomad_min_interval_s=8.0))
    assert gnomad.min_interval_s == 8.0
