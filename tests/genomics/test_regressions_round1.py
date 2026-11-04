"""Regression tests for the round 1 review fix in `genomics.cache.GenomicsHTTPClient.get_json` (contract 15.10).

`get_json` caches only bodies that parse as JSON. A transient HTML error page served with HTTP 200 must never
stick in the cache; a cached body that no longer parses is ignored and replaced by one fresh request.
`get_bytes` (and so `get_text`) still caches before any format check: that is the documented contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from bioagents.genomics.cache import HttpCache, cache_key
from tests.genomics.helpers import Router, json_response

URL = "https://rest.genenames.org/fetch/symbol/APOE"
PAYLOAD = {"response": {"numFound": 1, "docs": [{"hgnc_id": "HGNC:613", "symbol": "APOE"}]}}
HTML = b"<html><body>Service temporarily unavailable</body></html>"


def html_response() -> httpx.Response:
    return httpx.Response(200, content=HTML, headers={"content-type": "text/html"})


def cached_path(cache: HttpCache) -> Path:
    return cache.path_for(cache_key(URL))


def files_under(directory: Path) -> list[Path]:
    return [p for p in directory.rglob("*") if p.is_file()] if directory.exists() else []


def test_html_200_is_not_cached_and_the_next_call_fetches_json(make_http, cache_dir):
    cache = HttpCache(cache_dir)
    http, router = make_http(Router({"rest.genenames.org": [html_response(), json_response(PAYLOAD)]}), cache=cache)

    with pytest.raises(ValueError, match="not valid JSON"):
        http.get_json(URL)
    assert not cached_path(cache).exists()
    assert files_under(cache_dir) == []

    assert http.get_json(URL) == PAYLOAD
    assert len(router.requests) == 2
    assert json.loads(cached_path(cache).read_bytes()) == PAYLOAD


def test_a_bad_cached_body_is_replaced_by_one_fresh_request(make_http, cache_dir):
    cache = HttpCache(cache_dir)
    cache.write(cache_key(URL), HTML)
    http, router = make_http(Router({"rest.genenames.org": [json_response(PAYLOAD)]}), cache=cache)

    assert http.get_json(URL) == PAYLOAD
    assert len(router.requests) == 1
    assert json.loads(cached_path(cache).read_bytes()) == PAYLOAD

    # And now it is served from the cache.
    assert http.get_json(URL) == PAYLOAD
    assert len(router.requests) == 1


def test_a_valid_cached_json_body_is_served_with_no_request(make_http, cache_dir):
    cache = HttpCache(cache_dir)
    cache.write(cache_key(URL), json.dumps(PAYLOAD).encode("utf-8"))
    http, router = make_http(Router({}), cache=cache)  # any request would fail: no route

    assert http.get_json(URL) == PAYLOAD
    assert router.requests == []


def test_use_cache_false_writes_nothing(make_http, cache_dir):
    cache = HttpCache(cache_dir)
    http, router = make_http(Router({"rest.genenames.org": [json_response(PAYLOAD)]}), cache=cache)

    assert http.get_json(URL, use_cache=False) == PAYLOAD
    assert len(router.requests) == 1
    assert files_under(cache_dir) == []


def test_use_cache_false_ignores_an_existing_cached_body(make_http, cache_dir):
    cache = HttpCache(cache_dir)
    cache.write(cache_key(URL), json.dumps({"stale": True}).encode("utf-8"))
    http, router = make_http(Router({"rest.genenames.org": [json_response(PAYLOAD)]}), cache=cache)

    assert http.get_json(URL, use_cache=False) == PAYLOAD
    assert len(router.requests) == 1
    assert json.loads(cached_path(cache).read_bytes()) == {"stale": True}


def test_no_cache_writes_nothing(make_http, tmp_path):
    http, router = make_http(Router({"rest.genenames.org": [json_response(PAYLOAD), html_response()]}))
    before = files_under(tmp_path)

    assert http.get_json(URL) == PAYLOAD
    with pytest.raises(ValueError, match="not valid JSON"):
        http.get_json(URL)
    assert len(router.requests) == 2
    assert files_under(tmp_path) == before


def test_get_bytes_still_caches_a_non_json_body(make_http, cache_dir):
    cache = HttpCache(cache_dir)
    http, router = make_http(Router({"rest.genenames.org": [html_response()]}), cache=cache)

    assert http.get_bytes(URL) == HTML
    assert cached_path(cache).read_bytes() == HTML
    # Served from the cache on the next call: no second request.
    assert http.get_bytes(URL) == HTML
    assert len(router.requests) == 1
