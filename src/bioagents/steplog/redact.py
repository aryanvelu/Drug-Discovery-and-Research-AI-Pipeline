"""Secret redaction applied to every step record before any sink sees it (rule 8)."""
from __future__ import annotations

import dataclasses
import logging
import math
import re
from collections.abc import Mapping
from enum import Enum
from typing import Any

from pydantic import BaseModel, SecretBytes, SecretStr

_log = logging.getLogger(__name__)

REDACTED = "[REDACTED]"
MAX_STRING_CHARS = 10_000
_MAX_DEPTH = 50

_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|token|secret|password|authorization|credential)")
# Integer usage counters (e.g. input_tokens) match "token" but are not secrets; only these exact names are spared.
_COUNTER_KEYS = frozenset({
    "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "total_tokens", "max_tokens", "token_count",
})
_SECRET_VALUE = re.compile(
    # Generic "sk-" must not follow a letter or digit, so words like "risk-assessment-..." are left alone.
    # The literal "sk-ant-" prefix is distinctive enough to stay unbounded (a secret glued to text is still masked).
    r"sk-ant-[A-Za-z0-9_\-]+"
    r"|(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{20,}"
    r"|Bearer\s+[A-Za-z0-9._~+/=\-]+"
)
# Passwords: the part between "user:" and "@" in a connection string, and "password=value" / "password: value" in text.
_URL_PASSWORD = re.compile(r"(?P<head>://[^\s/:@]*:)(?P<pw>[^\s@]*)(?=@)")
_PASSWORD_ASSIGNMENT = re.compile(r"(?i)(?P<head>password\s*[=:]\s*)(?P<val>\S+)")


def _encodable(value: str) -> str:
    # Lone surrogates cannot be encoded as UTF-8, which would make JSON/Postgres sinks raise and lose the step.
    return value.encode("utf-8", "replace").decode("utf-8")


def encodable_text(value: str) -> str:
    """Return value with NUL characters removed and lone surrogates replaced; never raises."""
    return _encodable(value.replace("\x00", ""))


def encodable_tree(value: Any, _depth: int = 0) -> Any:
    """Return a copy of a JSON-like structure in which every string (including dict keys) is UTF-8 encodable.

    Only str, dict, list and tuple are rebuilt; other values are returned as they are. Never mutates the input.
    Sinks use this so a stray surrogate or NUL cannot make a write fail, even when called without StepLogger.
    """
    if isinstance(value, str):
        return encodable_text(value)
    if isinstance(value, (dict, list, tuple)) and _depth >= _MAX_DEPTH:
        return "[MAX_DEPTH]"  # same marker as redaction; also keeps recursion bounded
    if isinstance(value, dict):
        return {
            (encodable_text(k) if isinstance(k, str) else k): encodable_tree(v, _depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [encodable_tree(v, _depth + 1) for v in value]
    return value


def _redact_str(value: str) -> str:
    # Mask secrets on the full string first, so truncation cannot leave a partial secret behind.
    value = _SECRET_VALUE.sub(REDACTED, value)
    value = _URL_PASSWORD.sub(lambda m: m["head"] + REDACTED, value)
    value = _PASSWORD_ASSIGNMENT.sub(lambda m: m["head"] + REDACTED, value).replace("\x00", "")  # Postgres rejects NUL
    value = _encodable(value)
    if len(value) > MAX_STRING_CHARS:
        omitted = len(value) - MAX_STRING_CHARS
        value = f"{value[:MAX_STRING_CHARS]}...[truncated {omitted} chars]"
    return value


def _key_is_secret(key: str, value: Any) -> bool:
    if not _SECRET_KEY.search(key):
        return False
    return not (key.lower() in _COUNTER_KEYS and isinstance(value, int) and not isinstance(value, bool))


def _safe_str(value: Any) -> str:
    try:
        return str(value)
    except Exception:  # noqa: BLE001 - hostile __str__
        return f"<unprintable {type(value).__name__}>"


def _walk_safe(value: Any, depth: int, seen: set[int]) -> Any:
    try:
        return _walk(value, depth, seen)
    except Exception:  # noqa: BLE001 - redaction must never raise; fail closed
        return "[UNREDACTABLE]"


def _walk_items(items: Any, depth: int, seen: set[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in items:
        name = _encodable(key) if isinstance(key, str) else _redact_str(_safe_str(key))
        out[name] = REDACTED if _key_is_secret(name, val) else _walk_safe(val, depth + 1, seen)
    return out


def _walk(value: Any, depth: int, seen: set[int]) -> Any:
    """Return a redacted, JSON-friendly copy of value; never mutates it."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)  # JSON/Postgres reject NaN and inf
    if isinstance(value, str):
        return _redact_str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"  # raw bytes are never logged
    if isinstance(value, (SecretStr, SecretBytes)):
        return REDACTED
    if isinstance(value, Enum):
        return _walk(value.value, depth + 1, seen)
    if depth >= _MAX_DEPTH:
        return "[MAX_DEPTH]"

    is_dataclass = dataclasses.is_dataclass(value) and not isinstance(value, type)
    if isinstance(value, (Mapping, list, tuple, set, frozenset, BaseModel)) or is_dataclass:
        marker = id(value)
        if marker in seen:
            return "[CYCLE]"
        seen.add(marker)
        try:
            if isinstance(value, Mapping):
                return _walk_items(value.items(), depth, seen)
            if isinstance(value, BaseModel):
                items = [(name, getattr(value, name, None)) for name in type(value).model_fields]
                items += list((value.model_extra or {}).items())
                return _walk_items(items, depth, seen)
            if is_dataclass:
                items = [(f.name, getattr(value, f.name, None)) for f in dataclasses.fields(value)]
                return _walk_items(items, depth, seen)
            seq = [_walk_safe(v, depth + 1, seen) for v in value]
            return tuple(seq) if isinstance(value, tuple) else seq
        finally:
            seen.discard(marker)  # only ancestors count as cycles; shared siblings are fine

    return _redact_str(_safe_str(value))


def redact_default(value: Any) -> Any:
    """Return a redacted copy of value: secret keys and token-like strings masked, long strings truncated."""
    try:
        return _walk(value, 0, set())
    except Exception:  # noqa: BLE001 - never raise, never return the raw value
        _log.warning("redaction failed for %s; value dropped", type(value).__name__)
        return "[UNREDACTABLE]"
