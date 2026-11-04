"""LRU eviction inside the owner's disk budget (contract 15.5 "Disk budget", 15.8 "eviction touching files
outside the cache", CLAUDE.md rule 9).

Attacks: the cache must stay within `sc_cache_budget_gb`; eviction follows least-recently-used order; and it
must NEVER delete a file outside its directory, a file it did not create, a symlink (or its target), a file
whose size changed since it was recorded, or anything a hand-edited manifest points at via `..`.
"""
from __future__ import annotations

import json

import httpx
import pytest

from bioagents.config import Settings
from bioagents.llm.retry import RetryPolicy
from bioagents.singlecell import DownloadRefused, download_h5ad, evict_lru
from bioagents.singlecell.download import (
    MANIFEST_NAME,
    cache_usage_bytes,
    cached_file_name,
    gb_to_bytes,
    read_manifest,
)
from tests.genomics.helpers import Router
from tests.singlecell.helpers import make_dataset

TINY = Settings(sc_max_file_gb=1e-6, sc_cache_budget_gb=2.5e-6)
CAP = gb_to_bytes(TINY.sc_max_file_gb)
BUDGET = gb_to_bytes(TINY.sc_cache_budget_gb)
assert 2 * CAP <= BUDGET < 3 * CAP  # two full-size files fit, a third does not


def vid(i: int) -> str:
    return f"{i:08x}-0000-4000-8000-000000000000"


class Server:
    """Serves CAP bytes for any version id; records which were fetched."""

    def __init__(self) -> None:
        self.router = Router(default=lambda r: httpx.Response(200, content=b"d" * CAP))

    def fetched(self) -> list[str]:
        return [r.url.path.strip("/").removesuffix(".h5ad") for r in self.router.requests]


def get(i: int, cache_dir, server: Server, fake_time, stamp):
    return download_h5ad(
        make_dataset(version_id=vid(i), h5ad_bytes=CAP), cache_dir, settings=TINY,
        transport=httpx.MockTransport(server.router), sleep=fake_time.sleep, clock=fake_time.clock,
        rng=lambda: 0.5, now=stamp, retry=RetryPolicy(max_attempts=1),
    )


def present(cache_dir) -> set[str]:
    return {p.name for p in cache_dir.iterdir() if p.name.endswith(".h5ad")}


def write_manifest(cache_dir, files: dict[str, dict]) -> None:
    (cache_dir / MANIFEST_NAME).write_text(json.dumps({"files": files}), encoding="utf-8")


# --------------------------------------------------------------------------- budget and LRU order


def test_cache_never_exceeds_the_budget_across_many_downloads(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    server = Server()
    for i in range(1, 8):
        get(i, cache_dir, server, fake_time, stamp)
        assert cache_usage_bytes(cache_dir) <= BUDGET
    assert present(cache_dir) == {cached_file_name(vid(6)), cached_file_name(vid(7))}


def test_least_recently_downloaded_file_is_evicted_first(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    server = Server()
    get(1, cache_dir, server, fake_time, stamp)
    get(2, cache_dir, server, fake_time, stamp)
    get(3, cache_dir, server, fake_time, stamp)
    assert present(cache_dir) == {cached_file_name(vid(2)), cached_file_name(vid(3))}


def test_a_cache_hit_counts_as_use_for_lru(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    server = Server()
    get(1, cache_dir, server, fake_time, stamp)
    get(2, cache_dir, server, fake_time, stamp)
    get(1, cache_dir, server, fake_time, stamp)  # hit: 1 is now more recent than 2
    get(3, cache_dir, server, fake_time, stamp)
    assert present(cache_dir) == {cached_file_name(vid(1)), cached_file_name(vid(3))}
    assert server.fetched() == [vid(1), vid(2), vid(3)]


def test_evict_lru_deletes_in_last_used_order_and_stops_once_within_budget(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    stamps = {vid(1): 30.0, vid(2): 10.0, vid(3): 20.0}
    files = {}
    for v, last in stamps.items():
        (cache_dir / cached_file_name(v)).write_bytes(b"x" * 100)
        files[cached_file_name(v)] = {"bytes": 100, "sha256": "0" * 64, "last_used": last}
    write_manifest(cache_dir, files)
    deleted = evict_lru(cache_dir, budget_bytes=150)
    assert deleted == [cached_file_name(vid(2)), cached_file_name(vid(3))]
    assert present(cache_dir) == {cached_file_name(vid(1))}
    assert set(read_manifest(cache_dir)) == {cached_file_name(vid(1))}


def test_evict_lru_never_deletes_a_kept_file(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    name = cached_file_name(vid(1))
    (cache_dir / name).write_bytes(b"x" * 100)
    write_manifest(cache_dir, {name: {"bytes": 100, "last_used": 1.0}})
    assert evict_lru(cache_dir, budget_bytes=0, keep=frozenset({name})) == []
    assert (cache_dir / name).exists()


# --------------------------------------------------------------------------- what eviction must never touch


def test_foreign_files_in_the_cache_are_counted_but_never_deleted(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    notes = cache_dir / "my-own-analysis.h5ad"
    notes.write_bytes(b"n" * CAP)
    uuid_named = cache_dir / cached_file_name(vid(99))  # looks like ours, but no manifest row
    server = Server()
    get(1, cache_dir, server, fake_time, stamp)
    get(2, cache_dir, server, fake_time, stamp)  # notes + 1 + 2 > budget: 1 is evicted, notes kept
    assert notes.read_bytes() == b"n" * CAP
    assert present(cache_dir) == {notes.name, cached_file_name(vid(2))}
    assert cache_usage_bytes(cache_dir) <= BUDGET

    uuid_named.write_bytes(b"u" * CAP)  # now two foreign files hold 2 * CAP: no room can be made
    with pytest.raises(DownloadRefused):
        get(3, cache_dir, server, fake_time, stamp)
    assert notes.read_bytes() == b"n" * CAP
    assert uuid_named.read_bytes() == b"u" * CAP
    assert server.fetched() == [vid(1), vid(2)]  # the refused download was never requested


def test_files_outside_the_cache_dir_survive_even_with_a_zero_budget(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    sibling = tmp_path / cached_file_name(vid(1))  # same name, next to the cache dir
    sibling.write_bytes(b"s" * CAP)
    nested = cache_dir / "sub" / cached_file_name(vid(2))
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"z" * CAP)
    server = Server()
    get(1, cache_dir, server, fake_time, stamp)
    evict_lru(cache_dir, budget_bytes=0)
    assert sibling.read_bytes() == b"s" * CAP
    assert nested.read_bytes() == b"z" * CAP


def test_manifest_rows_escaping_with_dotdot_are_ignored(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    victim = tmp_path / "victim.h5ad"
    victim.write_bytes(b"v" * 100)
    abs_victim = tmp_path / f"{vid(5)}.h5ad"
    abs_victim.write_bytes(b"w" * 100)
    write_manifest(cache_dir, {
        "../victim.h5ad": {"bytes": 100, "last_used": 0.0},
        f"../{vid(5)}.h5ad": {"bytes": 100, "last_used": 0.0},
        str(abs_victim): {"bytes": 100, "last_used": 0.0},
        f"{vid(6)}.h5ad/../../victim.h5ad": {"bytes": 100, "last_used": 0.0},
    })
    (cache_dir / "filler.h5ad").write_bytes(b"f" * 100)  # forces eviction pressure
    assert evict_lru(cache_dir, budget_bytes=0) == []
    assert victim.read_bytes() == b"v" * 100
    assert abs_victim.read_bytes() == b"w" * 100
    assert (cache_dir / "filler.h5ad").exists()


def test_a_symlink_listed_in_the_manifest_is_never_deleted_nor_its_target(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    target = tmp_path / "precious.bin"
    target.write_bytes(b"p" * 100)
    link = cache_dir / cached_file_name(vid(1))
    link.symlink_to(target)
    write_manifest(cache_dir, {link.name: {"bytes": 100, "last_used": 0.0}})
    (cache_dir / cached_file_name(vid(2))).write_bytes(b"x" * 100)  # pressure, not ours
    assert evict_lru(cache_dir, budget_bytes=0) == []
    assert link.is_symlink()
    assert target.read_bytes() == b"p" * 100


def test_a_symlinked_directory_entry_pointing_outside_is_not_followed(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    outside_dir = tmp_path / "elsewhere"
    outside_dir.mkdir()
    real = outside_dir / cached_file_name(vid(1))
    real.write_bytes(b"r" * 100)
    (cache_dir / cached_file_name(vid(1))).symlink_to(real)
    write_manifest(cache_dir, {cached_file_name(vid(1)): {"bytes": 100, "last_used": 0.0}})
    assert evict_lru(cache_dir, budget_bytes=0) == []
    assert real.read_bytes() == b"r" * 100


def test_a_file_whose_size_changed_since_download_is_not_deleted(tmp_path, fake_time, stamp):
    cache_dir = tmp_path / "c"
    server = Server()
    path = get(1, cache_dir, server, fake_time, stamp)
    path.write_bytes(b"edited by hand" * 3)  # someone replaced our file
    deleted = evict_lru(cache_dir, budget_bytes=0)
    assert deleted == []
    assert path.read_bytes() == b"edited by hand" * 3


def test_a_directory_named_like_a_cached_file_is_not_removed(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    d = cache_dir / cached_file_name(vid(1))
    d.mkdir()
    (d / "inner.txt").write_text("keep")
    write_manifest(cache_dir, {d.name: {"bytes": 0, "last_used": 0.0}})
    (cache_dir / "pressure.h5ad").write_bytes(b"x" * 10)
    assert evict_lru(cache_dir, budget_bytes=0) == []
    assert (d / "inner.txt").read_text() == "keep"


def test_corrupt_manifest_deletes_nothing(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    ours = cache_dir / cached_file_name(vid(1))
    ours.write_bytes(b"x" * 100)
    (cache_dir / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    assert evict_lru(cache_dir, budget_bytes=0) == []
    assert ours.exists()


def test_manifest_with_a_nonnumeric_stamp_deletes_nothing(tmp_path):
    cache_dir = tmp_path / "c"
    cache_dir.mkdir()
    ours = cache_dir / cached_file_name(vid(1))
    ours.write_bytes(b"x" * 100)
    write_manifest(cache_dir, {ours.name: {"bytes": 100, "last_used": "yesterday"}})
    try:
        evict_lru(cache_dir, budget_bytes=0)
    except (ValueError, TypeError):
        pass  # failing loudly is acceptable; deleting is not
    assert ours.exists()


def test_eviction_on_a_missing_cache_dir_creates_nothing(tmp_path):
    cache_dir = tmp_path / "never-made"
    assert evict_lru(cache_dir, budget_bytes=0) == []
    assert not cache_dir.exists()
