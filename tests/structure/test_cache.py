"""The on-disk response cache (contract 14.1: "the cache never holds secrets").

The important property is the last one: a URL that looks like it carries a key or a token is never written
to disk, so a credential cannot leak into the cache directory even by accident.
"""
from __future__ import annotations

import json

import httpx
import pytest

from bioagents.structure import CachedResponse, ResponseCache, cache_key, fetch_protein
from bioagents.structure.cache import filter_headers

from . import helpers as h
from .conftest import Api

SECRET_URLS = [
    "https://rest.uniprot.org/uniprotkb/P10636.json?api_key=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?apikey=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?API-KEY=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?token=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?access_token=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?secret=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?password=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?access-key=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?signature=sk-super-secret",
    "https://rest.uniprot.org/uniprotkb/P10636.json?x=1&apiKey=sk-super-secret",
]


def store(cache: ResponseCache, url: str, *, text: str = "body", headers: dict[str, str] | None = None) -> None:
    cache.put("GET", url, None, status_code=200, headers=headers or {}, text=text)


# --------------------------------------------------------------------------------------------------
# A URL that carries a credential is never stored
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("url", SECRET_URLS)
def test_a_url_that_looks_like_it_carries_a_credential_is_not_cached(cache, url):
    store(cache, url, text="the response body")
    assert cache.get("GET", url) is None


@pytest.mark.parametrize("url", SECRET_URLS)
def test_nothing_is_written_to_disk_for_a_credential_bearing_url(cache, url):
    store(cache, url, text="the response body")
    files = list(cache.directory.glob("*")) if cache.directory.exists() else []
    assert files == [], f"the cache wrote {files} for a URL carrying a credential"


def test_a_credential_in_a_live_request_never_reaches_the_cache_directory(make_http, cache):
    api = Api().seed_proteins()
    http, _ = make_http(api, cache=cache)
    url = f"https://rest.uniprot.org/uniprotkb/{h.TAU_ID}.json"
    fetch_protein(http, h.TAU_ID)  # a normal call: cacheable
    http.get_json(url, params={"api_key": "sk-leak-me"})
    written = "".join(p.read_text(encoding="utf-8") for p in cache.directory.glob("*.json"))
    assert "sk-leak-me" not in written
    assert "api_key" not in written
    assert h.TAU_SEQUENCE[:20] in written, "the ordinary response is still cached"


def test_a_cached_url_without_a_credential_round_trips(cache):
    url = "https://rest.uniprot.org/uniprotkb/P10636.json"
    store(cache, url, text="hello", headers={"x-uniprot-release": "2026_03"})
    entry = cache.get("GET", url)
    assert isinstance(entry, CachedResponse)
    assert (entry.text, entry.status_code, entry.url) == ("hello", 200, url)
    assert entry.headers == {"x-uniprot-release": "2026_03"}


# --------------------------------------------------------------------------------------------------
# Header allow-list, keys, size, TTL, unreadable entries
# --------------------------------------------------------------------------------------------------


def test_only_allow_listed_headers_are_kept():
    kept = filter_headers(
        {
            "Content-Type": "application/json",
            "X-UniProt-Release": "2026_03",
            "Set-Cookie": "session=abc",
            "Authorization": "Bearer sk-ant-123",
            "X-RateLimit-Remaining": "9",
        }
    )
    assert kept == {"content-type": "application/json", "x-uniprot-release": "2026_03"}
    assert "set-cookie" not in kept and "authorization" not in kept


def test_a_response_header_carrying_a_token_is_not_written_to_disk(cache):
    url = "https://rest.uniprot.org/uniprotkb/P10636.json"
    store(cache, url, headers={"Authorization": "Bearer sk-ant-abc123", "Set-Cookie": "s=1"})
    written = "".join(p.read_text(encoding="utf-8") for p in cache.directory.glob("*.json"))
    assert "sk-ant-abc123" not in written and "Set-Cookie" not in written


def test_the_key_covers_method_url_and_body():
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    assert cache_key("GET", url) != cache_key("POST", url)
    assert cache_key("POST", url, b"{}") != cache_key("POST", url, b'{"a":1}')
    assert cache_key("get", url) == cache_key("GET", url)
    assert cache_key("GET", url + "?x=1") != cache_key("GET", url)


def test_a_post_body_distinguishes_two_cached_queries(cache):
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    cache.put("POST", url, b'{"acc":"P10636"}', status_code=200, headers={}, text="tau")
    cache.put("POST", url, b'{"acc":"P04062"}', status_code=200, headers={}, text="gba")
    assert cache.get("POST", url, b'{"acc":"P10636"}').text == "tau"
    assert cache.get("POST", url, b'{"acc":"P04062"}').text == "gba"
    assert cache.get("POST", url, b'{"acc":"P02649"}') is None


def test_a_body_over_the_size_limit_is_not_cached(tmp_path):
    cache = ResponseCache(tmp_path / "c", max_bytes=100)
    store(cache, "https://rest.uniprot.org/uniprotkb/P10636.json", text="x" * 101)
    assert cache.get("GET", "https://rest.uniprot.org/uniprotkb/P10636.json") is None
    store(cache, "https://rest.uniprot.org/uniprotkb/P04062.json", text="x" * 100)
    assert cache.get("GET", "https://rest.uniprot.org/uniprotkb/P04062.json") is not None


def test_a_multibyte_body_is_measured_in_bytes_not_characters(tmp_path):
    cache = ResponseCache(tmp_path / "c", max_bytes=10)
    store(cache, "https://rest.uniprot.org/x.json", text="αβγδε")  # 5 characters, 10 bytes
    assert cache.get("GET", "https://rest.uniprot.org/x.json") is not None
    store(cache, "https://rest.uniprot.org/y.json", text="αβγδεζ")  # 12 bytes
    assert cache.get("GET", "https://rest.uniprot.org/y.json") is None


def test_an_expired_entry_is_a_miss(tmp_path):
    clock = {"t": 1000.0}
    cache = ResponseCache(tmp_path / "c", ttl_s=60, now=lambda: clock["t"])
    store(cache, "https://rest.uniprot.org/x.json")
    assert cache.get("GET", "https://rest.uniprot.org/x.json") is not None
    clock["t"] += 61
    assert cache.get("GET", "https://rest.uniprot.org/x.json") is None


@pytest.mark.parametrize("kwargs", [{"ttl_s": 0}, {"ttl_s": -1}, {"max_bytes": 0}, {"max_bytes": -5}])
def test_the_cache_validates_its_own_settings(tmp_path, kwargs):
    with pytest.raises(ValueError):
        ResponseCache(tmp_path / "c", **kwargs)


def test_a_missing_directory_is_a_miss_not_a_crash(tmp_path):
    cache = ResponseCache(tmp_path / "never-created")
    assert cache.get("GET", "https://rest.uniprot.org/x.json") is None


def test_an_unreadable_entry_is_ignored(cache, caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="bioagents.structure.cache")
    url = "https://rest.uniprot.org/x.json"
    store(cache, url)
    cache.path_for(cache_key("GET", url)).write_text("{not json", encoding="utf-8")
    assert cache.get("GET", url) is None
    assert "not usable" in caplog.text


def test_an_entry_missing_a_field_is_ignored(cache):
    url = "https://rest.uniprot.org/x.json"
    store(cache, url)
    path = cache.path_for(cache_key("GET", url))
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["text"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert cache.get("GET", url) is None


def test_no_part_file_survives_a_successful_write(cache):
    store(cache, "https://rest.uniprot.org/x.json")
    assert [p.suffix for p in cache.directory.iterdir()] == [".json"]


# --------------------------------------------------------------------------------------------------
# The cache in use
# --------------------------------------------------------------------------------------------------


def test_a_repeated_lookup_is_served_from_the_cache(make_http, cache):
    api = Api().seed_proteins()
    http, _ = make_http(api, cache=cache)
    first = fetch_protein(http, h.TAU_ID)
    before = len(api.requests)
    second = fetch_protein(http, h.TAU_ID)
    assert len(api.requests) == before, "the second lookup made no request"
    assert second == first
    assert second.release == h.UNIPROT_RELEASE, "the release header survives the cache"


def test_a_failed_response_is_not_cached(make_http, cache):
    api = Api().seed_proteins()
    api.script = [httpx.Response(500, text="boom")]
    http, _ = make_http(api, cache=cache)
    fetch_protein(http, h.TAU_ID)
    entry = cache.get("GET", f"https://rest.uniprot.org/uniprotkb/{h.TAU_ID}.json")
    assert entry is not None and entry.status_code == 200
    assert "boom" not in entry.text


def test_two_different_accessions_are_cached_separately(make_http, cache):
    api = Api().seed_proteins()
    http, _ = make_http(api, cache=cache)
    assert len(fetch_protein(http, h.TAU_ID).sequence) == 758
    assert len(fetch_protein(http, h.APOE_ID).sequence) == 317
    assert len(fetch_protein(http, h.TAU_ID).sequence) == 758
    assert len(api.requests) == 2
