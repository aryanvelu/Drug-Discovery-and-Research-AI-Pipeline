"""Streaming H5AD download (contract 15.5 "Disk budget", 15.8 "a 2 GB file downloaded").

Attacks: oversize refused from the declared size before any byte moves; a server that sends more bytes than
declared, a content-length that disagrees with the API, a short body; a URL on the wrong host, over http,
with a query string, or naming another file; redirects; a .part file left behind; a half file visible under
the final name; a manifest without the real sha256.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterator

import httpx
import pytest

from bioagents.config import Settings
from bioagents.llm.errors import LLMBadRequestError, LLMConnectionError, LLMError
from bioagents.llm.retry import RetryPolicy
from bioagents.singlecell import DownloadRefused, download_h5ad
from bioagents.singlecell.download import (
    MANIFEST_NAME,
    cached_file_name,
    cached_sha256,
    gb_to_bytes,
    read_manifest,
)
from tests.genomics.helpers import Router
from tests.singlecell.helpers import ASSET_HOST, OTHER_VERSION_ID, VERSION_ID, asset_url, make_dataset

TINY = Settings(sc_max_file_gb=1e-6, sc_cache_budget_gb=2.5e-6)
CAP = gb_to_bytes(TINY.sc_max_file_gb)
BODY = bytes(range(256)) * 3 + b"tail-of-file"  # 780 bytes, under CAP


def stream_of(*chunks: bytes) -> Iterator[bytes]:
    """A body with no content-length header (chunked), so only the byte count can catch a lie."""
    yield from chunks


def run(dataset, cache_dir, router, fake_time, stamp, *, settings=TINY, attempts=3, **kw):
    return download_h5ad(
        dataset, cache_dir, settings=settings, transport=httpx.MockTransport(router),
        sleep=fake_time.sleep, clock=fake_time.clock, rng=lambda: 0.5, now=stamp,
        retry=RetryPolicy(max_attempts=attempts), **kw,
    )


def leftovers(cache_dir) -> list[str]:
    """Every file in the cache other than the manifest."""
    if not cache_dir.exists():
        return []
    return sorted(p.name for p in cache_dir.iterdir() if not p.name.startswith(MANIFEST_NAME))


# --------------------------------------------------------------------------- size caps, before any byte


def test_two_gb_file_refused_before_any_request_and_before_the_cache_dir_exists(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(200, content=b"x"))
    cache_dir = tmp_path / "cache"
    with pytest.raises(DownloadRefused) as info:
        run(make_dataset(h5ad_bytes=2_000_000_000), cache_dir, router, fake_time, stamp, settings=Settings())
    assert "1.5 GB" in str(info.value)
    assert router.requests == []
    assert not cache_dir.exists()


def test_whole_taxonomy_size_always_refused(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(200))
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=52_000_000_000), tmp_path / "c", router, fake_time, stamp, settings=Settings())
    assert router.requests == []


def test_declared_size_exactly_at_the_cap_is_allowed_and_one_byte_over_is_not(tmp_path, fake_time, stamp):
    body = b"z" * CAP
    router = Router(default=lambda r: httpx.Response(200, content=body))
    path = run(make_dataset(h5ad_bytes=CAP), tmp_path / "c", router, fake_time, stamp)
    assert path.read_bytes() == body

    router2 = Router(default=lambda r: httpx.Response(200, content=body + b"z"))
    with pytest.raises(DownloadRefused):
        run(make_dataset(version_id=OTHER_VERSION_ID, h5ad_bytes=CAP + 1), tmp_path / "c2", router2, fake_time, stamp)
    assert router2.requests == []


def test_file_under_the_per_file_cap_but_over_the_whole_budget_is_refused(tmp_path, fake_time, stamp):
    settings = Settings(sc_max_file_gb=1.0, sc_cache_budget_gb=1e-6)
    router = Router(default=lambda r: httpx.Response(200))
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=5000), tmp_path / "c", router, fake_time, stamp, settings=settings)
    assert router.requests == []


@pytest.mark.parametrize("declared", [0, -1])
def test_no_usable_declared_size_is_refused(tmp_path, fake_time, stamp, declared):
    router = Router(default=lambda r: httpx.Response(200))
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=declared), tmp_path / "c", router, fake_time, stamp)
    assert router.requests == []


# --------------------------------------------------------------------------- the server lies about the size


def test_content_length_disagreeing_with_the_api_is_refused_and_leaves_nothing(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(
        200, content=BODY, headers={"content-length": str(len(BODY) + 5)}))
    cache_dir = tmp_path / "c"
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert leftovers(cache_dir) == []
    assert read_manifest(cache_dir) == {}


def test_body_larger_than_declared_without_content_length_is_cut_off(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(200, content=stream_of(BODY, b"EXTRA-BYTES")))
    cache_dir = tmp_path / "c"
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert leftovers(cache_dir) == []
    assert read_manifest(cache_dir) == {}


def test_body_much_larger_than_the_cap_never_lands_on_disk(tmp_path, fake_time, stamp):
    # The declared size is fine; the server streams 10x the cap. Nothing above the declared size is kept.
    big = b"q" * (10 * CAP)
    router = Router(default=lambda r: httpx.Response(200, content=stream_of(*[big[i:i + 97] for i in range(0, len(big), 97)])))
    cache_dir = tmp_path / "c"
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=CAP), cache_dir, router, fake_time, stamp)
    assert leftovers(cache_dir) == []


def test_short_body_is_retried_with_backoff_then_fails_and_leaves_nothing(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(200, content=stream_of(BODY[:100])))
    cache_dir = tmp_path / "c"
    with pytest.raises(LLMConnectionError):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp, attempts=3)
    assert len(router.requests) == 3
    assert fake_time.sleeps == [1.0, 2.0]  # exponential, jitter neutral at rng=0.5
    assert leftovers(cache_dir) == []
    assert read_manifest(cache_dir) == {}


def test_short_body_with_honest_looking_content_length_is_not_accepted(tmp_path, fake_time, stamp):
    # content-length says the declared size, but fewer bytes arrive.
    def short(request):
        return httpx.Response(200, content=stream_of(BODY[:10]), headers={"content-length": str(len(BODY))})

    router = Router(default=short)
    cache_dir = tmp_path / "c"
    with pytest.raises(LLMError):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp, attempts=2)
    assert not (cache_dir / cached_file_name(VERSION_ID)).exists()
    assert leftovers(cache_dir) == []


def test_short_body_then_full_body_succeeds_after_one_backoff(tmp_path, fake_time, stamp):
    router = Router({ASSET_HOST: [
        httpx.Response(200, content=stream_of(BODY[:50])),
        httpx.Response(200, content=BODY),
    ]})
    path = run(make_dataset(h5ad_bytes=len(BODY)), tmp_path / "c", router, fake_time, stamp)
    assert path.read_bytes() == BODY
    assert fake_time.sleeps == [1.0]
    assert cached_sha256(tmp_path / "c", VERSION_ID) == hashlib.sha256(BODY).hexdigest()


def test_server_error_is_retried_but_client_error_is_not(tmp_path, fake_time, stamp):
    router = Router({ASSET_HOST: [httpx.Response(503), httpx.Response(200, content=BODY)]})
    assert run(make_dataset(h5ad_bytes=len(BODY)), tmp_path / "a", router, fake_time, stamp).read_bytes() == BODY

    router404 = Router(default=lambda r: httpx.Response(404))
    with pytest.raises(LLMBadRequestError):
        run(make_dataset(h5ad_bytes=len(BODY)), tmp_path / "b", router404, fake_time, stamp)
    assert len(router404.requests) == 1


def test_download_over_its_time_limit_is_abandoned(tmp_path, fake_time, stamp):
    def slow_chunks():
        for i in range(0, len(BODY), 100):
            fake_time.now += 40.0  # each chunk takes 40 s of (fake) time
            yield BODY[i:i + 100]

    router = Router(default=lambda r: httpx.Response(200, content=slow_chunks()))
    cache_dir = tmp_path / "c"
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp, max_duration_s=100.0)
    assert leftovers(cache_dir) == []


# --------------------------------------------------------------------------- the URL


@pytest.mark.parametrize(
    "url",
    [
        f"http://{ASSET_HOST}/{VERSION_ID}.h5ad",                           # not https
        f"https://evil.example.org/{VERSION_ID}.h5ad",                       # wrong host
        f"https://{ASSET_HOST}.evil.example.org/{VERSION_ID}.h5ad",          # look-alike host
        f"https://api.cellxgene.cziscience.com/{VERSION_ID}.h5ad",           # the API host, not the asset host
        f"https://{ASSET_HOST}/{VERSION_ID}.h5ad?download=1",                # query string
        f"https://{ASSET_HOST}/{VERSION_ID}.h5ad#frag",                      # fragment
        f"https://user:pw@{ASSET_HOST}/{VERSION_ID}.h5ad",                   # credentials
        f"https://{ASSET_HOST}:8443/{VERSION_ID}.h5ad",                      # port
        f"https://{ASSET_HOST}/{OTHER_VERSION_ID}.h5ad",                     # another version's file
        f"https://{ASSET_HOST}/{VERSION_ID}.rds",                            # another format
        f"https://{ASSET_HOST}/sub/{VERSION_ID}.h5ad",                       # another path
        f"https://{ASSET_HOST}/../{VERSION_ID}.h5ad",                        # traversal
        f"https://{ASSET_HOST}/%2e%2e/{VERSION_ID}.h5ad",                    # encoded traversal
        "file:///etc/passwd",
        "",
    ],
)
def test_bad_asset_urls_are_refused_before_any_request(tmp_path, fake_time, stamp, url):
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    cache_dir = tmp_path / "c"
    with pytest.raises(DownloadRefused):
        run(make_dataset(url=url, h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert router.requests == []
    assert not cache_dir.exists()


@pytest.mark.parametrize("version_id", ["../../etc/passwd", "not-a-uuid", "AAAAAAAA-BBBB-4CCC-8DDD-EEEEEEEEEEEE", ""])
def test_a_version_id_that_is_not_a_uuid_is_refused(tmp_path, fake_time, stamp, version_id):
    url = f"https://{ASSET_HOST}/{version_id}.h5ad"
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    with pytest.raises(DownloadRefused):
        run(make_dataset(version_id=version_id, url=url, h5ad_bytes=len(BODY)), tmp_path / "c", router,
            fake_time, stamp)
    assert router.requests == []


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirects_are_not_followed(tmp_path, fake_time, stamp, status):
    target = f"https://{ASSET_HOST}/{OTHER_VERSION_ID}.h5ad"
    router = Router({
        f"{ASSET_HOST}/{VERSION_ID}": httpx.Response(status, headers={"location": target}),
        f"{ASSET_HOST}/{OTHER_VERSION_ID}": httpx.Response(200, content=BODY),
    })
    cache_dir = tmp_path / "c"
    with pytest.raises(LLMError):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert router.targets == [f"{ASSET_HOST}/{VERSION_ID}.h5ad"]
    assert not (cache_dir / cached_file_name(VERSION_ID)).exists()
    assert leftovers(cache_dir) == []


def test_request_carries_a_descriptive_user_agent(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    run(make_dataset(h5ad_bytes=len(BODY)), tmp_path / "c", router, fake_time, stamp)
    assert router.requests[0].headers["user-agent"].startswith("bioagents")
    assert str(router.requests[0].url) == asset_url()


# --------------------------------------------------------------------------- temp file, atomic rename, manifest


def test_body_streams_to_a_part_file_and_the_final_name_appears_only_at_the_end(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    final = cache_dir / cached_file_name(VERSION_ID)
    seen: dict[str, object] = {}

    def watched():
        yield BODY[:200]
        seen["final_exists_mid_stream"] = final.exists()
        seen["parts_mid_stream"] = [p.name for p in cache_dir.iterdir() if p.name.endswith(".part")]
        yield BODY[200:]

    router = Router(default=lambda r: httpx.Response(200, content=watched()))
    path = run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert seen["final_exists_mid_stream"] is False
    assert len(seen["parts_mid_stream"]) == 1
    assert path == final and final.read_bytes() == BODY
    assert [p.name for p in cache_dir.iterdir() if p.name.endswith(".part")] == []


def test_failure_mid_stream_removes_the_part_file(tmp_path, fake_time, stamp):
    def broken():
        yield BODY[:300]
        raise httpx.ReadError("connection reset")

    router = Router(default=lambda r: httpx.Response(200, content=broken()))
    cache_dir = tmp_path / "c"
    with pytest.raises(LLMError):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp, attempts=1)
    assert leftovers(cache_dir) == []


def test_manifest_records_real_sha256_size_and_version(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    cache_dir = tmp_path / "c"
    run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    entry = read_manifest(cache_dir)[cached_file_name(VERSION_ID)]
    assert entry["sha256"] == hashlib.sha256(BODY).hexdigest()
    assert entry["bytes"] == len(BODY)
    assert entry["dataset_version_id"] == VERSION_ID
    assert cached_sha256(cache_dir, VERSION_ID) == hashlib.sha256(BODY).hexdigest()


def test_second_call_is_served_from_cache_and_refreshes_lru_stamp(tmp_path, fake_time, stamp):
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    cache_dir = tmp_path / "c"
    run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    first = read_manifest(cache_dir)[cached_file_name(VERSION_ID)]["last_used"]
    run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert len(router.requests) == 1
    assert read_manifest(cache_dir)[cached_file_name(VERSION_ID)]["last_used"] > first


def test_foreign_file_under_the_final_name_with_another_size_is_refused_and_untouched(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    foreign = cache_dir / cached_file_name(VERSION_ID)
    foreign.write_bytes(b"somebody else's file")
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert foreign.read_bytes() == b"somebody else's file"
    assert router.requests == []


def test_foreign_file_with_matching_size_is_used_read_only_and_never_adopted(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    foreign = cache_dir / cached_file_name(VERSION_ID)
    foreign.write_bytes(b"f" * len(BODY))
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    path = run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert path == foreign
    assert router.requests == []
    assert cached_file_name(VERSION_ID) not in read_manifest(cache_dir)


def test_symlink_under_the_final_name_is_refused_and_its_target_untouched(tmp_path, fake_time, stamp):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"o" * len(BODY))
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    (cache_dir / cached_file_name(VERSION_ID)).symlink_to(outside)
    router = Router(default=lambda r: httpx.Response(200, content=BODY))
    with pytest.raises(DownloadRefused):
        run(make_dataset(h5ad_bytes=len(BODY)), cache_dir, router, fake_time, stamp)
    assert outside.read_bytes() == b"o" * len(BODY)
    assert router.requests == []
