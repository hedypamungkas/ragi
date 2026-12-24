"""ragi/provenance -- what a built pipeline is: resolved config (no secrets) and corpus hash."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import PureWindowsPath  # splits on both / and \\
from typing import Any
from urllib.parse import urlsplit, urlunsplit

REDACTED = "<redacted>"
_SECRET_KEY = re.compile(
    r"(^|_)(api_?key|access_key(_id)?|private_key|tokens?|secrets?|password|passwd|credentials?"
    r"|authorization|auth|headers|cookies?|dsn)($|_)",
    re.IGNORECASE,
)
# Where the files are is machine-specific, and an absolute path often contains a user name. What the
# files contain is covered by the corpus hash.
_NOT_RECORDED = ("documents", "document_cache_path", "enabled")
_ABSOLUTE_PATH = re.compile(r"[/~\\]|[A-Za-z]:[/\\]")


@dataclass(frozen=True)
class PipelineInfo:
    """Attached by ``build_pipeline`` to the retriever it returns."""

    config: dict[str, Any]
    corpus_hash: str


def recorded_config(conf: dict[str, Any]) -> dict[str, Any]:
    """The part of a resolved config that is recorded and hashed: no secrets, no file locations."""
    return redact({k: v for k, v in conf.items() if k not in _NOT_RECORDED})


def redact(value: Any, key: str = "") -> Any:
    """Copy ``value`` as plain JSON data without secrets or directories.

    Values of secret-looking keys are replaced, and URLs lose their user info and query string
    (signed links). ``*_env`` keys name an environment variable, so they are kept. ``path`` values
    and absolute paths are reduced to the file name.
    """
    if _SECRET_KEY.search(key) and not key.lower().endswith("_env"):
        return None if value is None else REDACTED
    if isinstance(value, dict):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(str(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        if "://" in value:
            return _strip_url(value)
        return PureWindowsPath(value).name if key == "path" or _ABSOLUTE_PATH.match(value) else value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return type(value).__name__


def _strip_url(text: str) -> str:
    try:
        url = urlsplit(text)
    except ValueError:
        return REDACTED
    if url.scheme == "file":
        return PureWindowsPath(url.path).name
    return urlunsplit((url.scheme, url.netloc.rpartition("@")[2], url.path, "", ""))


def hash_corpus(texts: list[str]) -> str:
    """Hash the parsed documents, independent of file order, location and chunking."""
    digests = sorted(hashlib.sha256(t.encode("utf-8", "surrogatepass")).hexdigest() for t in texts)
    return hash_json(digests)


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]
