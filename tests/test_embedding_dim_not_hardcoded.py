"""Test fixtures must take the embedding dimension from config, never from a literal.

Wave 7 (contract 18.12) moved embeddings from OpenAI `text-embedding-3-large` at 1536 dims to the local
BAAI/bge-large-en-v1.5 at 1024, and 122 tests failed at once because they built fixture vectors from the
literal 1536. Replacing one literal with another would set the same trap for the next change, so this test
fails on any dimension literal in test code: vectors come from `bioagents.config.EMBEDDING_DIM`.

Scope and exceptions:
  * only `tests/` is scanned. Library code may name a dimension where that is the fact being stated
    (`config.EMBEDDING_DIM`, `local_embedder.LOCAL_EMBEDDING_DIM`, migrations 0001, 0005 and 0010).
  * `tests/db/test_init_sql.py` pins the dimension each migration states on purpose: an applied
    migration is history and is never rewritten, so those literals are the assertions.
  * a negative literal (`-1536`) is a deliberately invalid argument, not a dimension, and is allowed.
  * comments and docstrings may mention a number in prose; code may not.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from bioagents.config import EMBEDDING_DIM

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = REPO_ROOT / "tests"

# The dimension in force and the one it replaced. Either one spelled out in a fixture is the bug.
BANNED_DIMS = (1024, 1536)

ALLOWED_FILES = {
    # Pins the dimension each migration states: 0001's 1536, 0005's move to 1024, 0010's move back to 1536.
    "tests/db/test_init_sql.py",
    # The dimension itself is this file's subject: it tests LocalEmbedder's 1024 and the rejection of
    # 1023/1025/1536-dimensional output, so the numbers are the assertions.
    "tests/retrieval/test_local_embedder.py",
    "tests/test_embedding_dim_not_hardcoded.py",
    # Contract 18.46: the dimension is the subject: it parses "vector(1024)" / "vector(1536)" column types from
    # Postgres and checks that error messages name the configured and embedder dimensions, so the numbers are
    # the assertions. Its fixture vectors still come from EMBEDDING_DIM.
    "tests/retrieval/test_embedding_dim_18_46.py",
}

# No leading "-" (a negative test value), no neighbouring word character or dot (so 10240 and 1.1024 pass).
NUMBER = re.compile(r"(?<![-\w.])(%s)(?![\w.])" % "|".join(str(dim) for dim in BANNED_DIMS))


def python_files() -> list[Path]:
    return sorted(path for path in TESTS_DIR.rglob("*.py") if path.is_file())


def code_lines(path: Path) -> list[tuple[int, str]]:
    """Source lines with comments and block docstrings removed: prose may name a number, code may not."""
    lines: list[tuple[int, str]] = []
    in_docstring = False
    delimiter = ""
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if in_docstring:
            if delimiter in text:
                in_docstring = False
            continue
        one_line_docstring = False
        for quote in ('"""', "'''"):
            if text == quote or (text.startswith(quote) and not text.endswith(quote)):
                in_docstring, delimiter = True, quote
                break
            if text.startswith(quote) and text.endswith(quote) and len(text) > 2 * len(quote):
                one_line_docstring = True  # prose on one line, e.g. a short docstring
                break
        if in_docstring or one_line_docstring or text.startswith("#"):
            continue
        lines.append((number, re.sub(r"\s+#.*$", "", text)))
    return lines


def test_config_holds_the_default_embedders_dimension() -> None:
    """OpenAI text-embedding-3-small is 1536-dimensional; the schema column follows it via migration 0010."""
    assert EMBEDDING_DIM == 1536


def test_the_scan_sees_the_test_suite() -> None:
    """A broken glob would make every case below pass for the wrong reason."""
    names = {str(path.relative_to(REPO_ROOT)) for path in python_files()}
    assert len(names) > 100
    assert {"tests/retrieval/test_search.py", "tests/ingest/test_pipeline.py"} <= names


@pytest.mark.parametrize("path", python_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_test_file_hardcodes_the_embedding_dimension(path: Path) -> None:
    relative = str(path.relative_to(REPO_ROOT))
    if relative in ALLOWED_FILES:
        pytest.skip(f"{relative} pins a dimension on purpose")
    offenders = [f"{relative}:{number}: {text}" for number, text in code_lines(path) if NUMBER.search(text)]
    assert not offenders, (
        "build vectors from bioagents.config.EMBEDDING_DIM instead of a literal:\n" + "\n".join(offenders)
    )
