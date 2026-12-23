"""ragi/ingest/doc_ids -- unique document IDs for a corpus.

Retrievers index by chunk ID, and a chunk ID starts with its document ID, so two documents must
never share one. The ID is the path relative to the configured source, without the extension:
``notes.md`` is ``notes`` and ``team_a/notes.md`` is ``team_a/notes``.
"""

from __future__ import annotations

import glob
import hashlib
import logging
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

_logger = logging.getLogger(__name__)


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def glob_root(pattern: str) -> Path:
    """The leading part of a glob pattern that has no wildcard."""
    path = Path(pattern)
    for i, part in enumerate(path.parts):
        if glob.has_magic(part):
            return Path(*path.parts[:i])
    return path.parent


def _doc_id(name: str, origin: str, attempt: int, index: int) -> str:
    path = PurePosixPath(name)
    if attempt == 0:
        return str(path.with_name(path.stem)) if path.stem else name
    if attempt == 1:
        return str(path)
    hashed = f"{path}-{short_hash(origin)}"
    return hashed if attempt == 2 else f"{hashed}-{index}"


def assign_doc_ids(docs: list[tuple[str, str]]) -> list[str]:
    """Return one unique ID per ``(relative name, origin)``.

    Documents that would share an ID all get their extension added, then a short hash of their
    origin, so an ID never depends on the order the documents are listed in. The origin (a path or
    URL) is only hashed, because it may hold a local directory or a signed query string.
    """
    attempts = [0] * len(docs)
    shared_ids: list[str] = []
    while True:
        ids = [_doc_id(name, origin, attempts[i], i) for i, (name, origin) in enumerate(docs)]
        groups: dict[str, list[int]] = defaultdict(list)
        for i, doc_id in enumerate(ids):
            groups[doc_id].append(i)
        shared = {doc_id: members for doc_id, members in groups.items() if len(members) > 1}
        if not shared:
            break
        shared_ids += [doc_id for doc_id, members in shared.items() if attempts[members[0]] == 0]
        for members in shared.values():
            for i in members:
                attempts[i] += 1
    for doc_id in shared_ids:
        _logger.warning("Several documents share the ID %r; each gets a longer ID", doc_id)
    return ids


def check_unique_ids(chunks: Iterable) -> None:
    """Raise if two chunks share an ID: one would silently replace the other in an index."""
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.id in seen:
            raise ValueError(f"Two chunks have the ID {chunk.id!r}; every chunk in a corpus needs its own ID")
        seen.add(chunk.id)
