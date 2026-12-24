"""ragi/vectorstore/chroma -- ChromaDB-backed VectorStore.

Import-gated behind the ``vectorstore-chroma`` extra (``chromadb``). Delegates storage +
ANN to a Chroma collection. The client kind is chosen from ``path``:

- ``path`` is an ``http(s)://`` URL -> ``chromadb.HttpClient(...)`` for that server. Without a port
  the URL default applies (80 / 443, not Chroma's 8000); a path prefix is kept, and
  ``user:password@`` is sent as basic auth. Token auth: chromadb's own ``CHROMA_CLIENT_AUTH_*``.
- ``path`` is a local directory -> ``chromadb.PersistentClient(path=path)`` (on-disk)
- ``path`` is None -> ``chromadb.EphemeralClient()`` (in-process, lost on exit)

New collections use cosine distance. Scores are cosine similarity in every collection, including those
created by earlier versions with Chroma's default L2. Filters behave like
:func:`ragi.ingest.filters.matches_filter`: Chroma applies the part it supports and ragi checks the rest.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import re
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from ragi.errors import LLMInvalidRequestError
from ragi.ingest.filters import matches_filter
from ragi.types import Chunk, RetrievalResult, check_top_k
from ragi.vectorstore._base import CORPUS_KEY, HASH_KEY, BaseVectorStore, Mark, StoredRow, cosine, without_mark

if TYPE_CHECKING:
    from ragi.protocols import EmbeddingClient

_logger = logging.getLogger(__name__)
_METHOD = "vectorstore:chroma"
_PAGE = 500  # rows per read; older SQLite builds allow 999 parameters

try:
    import chromadb  # type: ignore[import-not-found]

    _HAS_CHROMA = True
except ImportError:  # pragma: no cover - exercised via the construct-time gate
    chromadb = None  # type: ignore[assignment]
    _HAS_CHROMA = False


_INSTALL_HINT = "pip install 'ragi[vectorstore-chroma]'"


def _require_chroma() -> None:
    if not _HAS_CHROMA:
        raise LLMInvalidRequestError(f"(vectorstore-chroma) chromadb required: {_INSTALL_HINT}")
    # These versions build the stored embedding function while opening a collection, before
    # _require_own_settings can look at it.
    version = getattr(chromadb, "__version__", "")
    if re.fullmatch(r"1\.0\.(\d|1[01])", version):
        raise LLMInvalidRequestError(
            f"(vectorstore-chroma) chromadb {version} is not supported: pip install -U 'chromadb>=1.0.12'"
        )


def _looks_like_url(s: str) -> bool:
    """True for any URL, and for ``host:port`` without a scheme (never meant as a folder name)."""
    return "://" in s or re.match(r"[\w.-]+:\d+(/|$)", s) is not None


def _http_client_args(url: str) -> dict[str, Any]:
    """Turn the configured server URL into ``chromadb.HttpClient`` arguments."""
    problem = None
    try:
        parts = urlsplit(url)
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
        if parts.scheme not in ("http", "https"):
            problem = "it must start with http:// or https://"
        elif not parts.hostname:
            problem = "it has no hostname"
        elif parts.query or parts.fragment:
            problem = "a query string or fragment is not supported"
    except ValueError:
        problem = "the host or port is malformed"
    if problem:  # raised here, without the URL or a cause: either could repeat a password
        raise LLMInvalidRequestError(f"(vectorstore-chroma) invalid Chroma server URL: {problem}")
    headers = None
    if parts.username is not None:
        credentials = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
        headers = {"Authorization": "Basic " + base64.b64encode(credentials.encode()).decode()}
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return {
        # A full URL, because chromadb drops a path prefix given any other way.
        "host": f"{parts.scheme}://{host}:{port}{parts.path.rstrip('/')}",
        "port": port,
        "ssl": parts.scheme == "https",
        "headers": headers,
    }


def _stored_embedding_settings(node: Any) -> Iterator[Any]:
    """Yield every ``embedding_function`` entry in raw collection settings."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "keys" and isinstance(value, dict):  # field name -> settings; names are user data
                for field in value.values():
                    yield from _stored_embedding_settings(field)
            elif key == "embedding_function":
                yield value
            else:
                yield from _stored_embedding_settings(value)


def _require_own_settings(collection: Any, name: str) -> None:
    """Refuse a collection whose stored settings name an embedding function ragi did not set.

    Chroma builds that function inside this process when chunks are added. Only the raw JSON is read
    here: the ``configuration`` and ``schema`` properties would build it.
    """
    model = getattr(collection, "_model", None)
    raw = [getattr(collection, "configuration_json", None), getattr(model, "serialized_schema", None)]
    for setting in _stored_embedding_settings({"configuration": raw[0], "schema": raw[1]}):
        if setting is None:
            continue
        kind = setting.get("type") if isinstance(setting, dict) else None
        # "default" is what ragi 1.0.1 stored; Chroma builds nothing for "legacy" and "unknown".
        if kind in ("legacy", "unknown") or (kind == "known" and setting.get("name") == "default"):
            continue
        raise LLMInvalidRequestError(
            f"(vectorstore-chroma) collection {name!r} has an embedding function that was not created by ragi. "
            "Use another collection name, or index again into a new collection."
        )


def _open_or_create(client: Any, name: str) -> Any:
    """Open the collection, or create it with cosine distance. An existing one keeps its distance setting."""
    with contextlib.suppress(Exception):  # "not found" has a different type in each chromadb version
        return client.get_collection(name=name, embedding_function=None)
    try:
        return client.create_collection(name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    except Exception as error:
        try:  # another process may have created it in the meantime
            return client.get_collection(name=name, embedding_function=None)
        except Exception:  # noqa: BLE001
            raise error from None


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _clauses(field: str, op: str, value: object) -> list[dict] | None:
    """Chroma's form of one condition, or ``None`` if it has none."""
    if op == "$eq":
        if _number(value):  # as a range, because chromadb 0.5.0 does not find a stored 2 with 2.0
            return [{field: {"$gte": value}}, {field: {"$lte": value}}]
        return [{field: {"$eq": value}}] if isinstance(value, (str, bool)) else None
    if op in ("$gte", "$gt", "$lte", "$lt"):
        return [{field: {op: value}}] if _number(value) else None
    if op == "$in" and value and {type(v) for v in value} in ({str}, {int}):
        return [{field: {"$in": list(value)}}]
    return None


def _where(filt: dict | None) -> tuple[dict | None, bool]:
    """Chroma's form of a filter, and whether it covers the whole filter.

    Chroma accepts one condition per clause, orders only numbers, and needs a non-empty ``$in`` list of
    a single type.
    """
    clauses: list[dict] = []
    exact = True
    for field, clause in (filt or {}).items():
        conditions = list(clause.items()) if isinstance(clause, dict) else [("$eq", clause)]
        for op, value in conditions:
            supported = None if op == "$eq" and isinstance(clause, dict) else _clauses(field, op, value)
            clauses += supported or []
            exact = exact and supported is not None
    where = clauses[0] if len(clauses) == 1 else {"$and": clauses} if clauses else None
    return where, exact


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB collection backend (persistent / HTTP / ephemeral).

    ``add`` keeps a stored row whose chunk has changed, as Chroma's own ``add`` does, and counts it as
    ``outdated``. Use ``sync`` to replace it.
    """

    _add_replaces = False

    def __init__(
        self,
        embedder: EmbeddingClient | None = None,
        collection: str = "ragi",
        path: str | None = None,
    ):
        _require_chroma()
        self._embedder = embedder
        if path is not None and _looks_like_url(path):
            client = chromadb.HttpClient(**_http_client_args(path))  # type: ignore[union-attr]
        elif path is not None:
            client = chromadb.PersistentClient(path=path)  # type: ignore[union-attr]
        else:
            client = chromadb.EphemeralClient()  # type: ignore[union-attr]
        # chromadb 0.5.0 has the limit as a property instead of a method
        self._batch_size: int = (
            client.get_max_batch_size() if hasattr(client, "get_max_batch_size") else client.max_batch_size
        )
        # ragi always supplies embeddings, so the collection needs no embedding function.
        self._collection = _open_or_create(client, collection)
        _require_own_settings(self._collection, collection)
        self._warned_about_distance = False

    def _pages(self, ids: list[str] | None, include: list[str], where: dict | None = None) -> Iterator[dict]:
        """Read rows in pages, because one request for a large collection can exceed Chroma's limits."""
        if ids is not None:
            for start in range(0, len(ids), _PAGE):
                yield self._collection.get(ids=ids[start : start + _PAGE], include=include)
            return
        offset = 0
        while True:
            page = self._collection.get(limit=_PAGE, offset=offset, include=include, where=where)
            yield page
            offset += _PAGE
            if len(page["ids"]) < _PAGE:
                return

    def _stored(self, ids: list[str] | None) -> dict[str, StoredRow]:
        rows: dict[str, StoredRow] = {}
        for page in self._pages(ids, ["metadatas"]):
            for cid, meta in zip(page["ids"], page["metadatas"], strict=True):
                meta = meta or {}
                rows[cid] = StoredRow(Mark(meta.get(HASH_KEY), meta.get(CORPUS_KEY)))
        without_hash = [cid for cid, row in rows.items() if row.mark.hash is None]
        for page in self._pages(without_hash, ["documents"]):
            for cid, content in zip(page["ids"], page["documents"], strict=True):
                rows[cid] = StoredRow(rows[cid].mark, content)
        return rows

    def _write(self, chunks: list[Chunk], marks: list[Mark]) -> None:
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start : start + self._batch_size]
            self._collection.upsert(
                ids=[c.id for c in batch],
                embeddings=[c.embedding for c in batch],
                documents=[c.content for c in batch],
                # Chroma has no doc_id field, so it travels in the metadata.
                metadatas=[
                    {**without_mark(c.metadata), "doc_id": c.doc_id, **mark.as_metadata()}
                    for c, mark in zip(batch, marks[start : start + self._batch_size], strict=True)
                ],
            )

    def _delete(self, ids: list[str]) -> None:
        for start in range(0, len(ids), self._batch_size):
            self._collection.delete(ids=ids[start : start + self._batch_size])

    async def search(
        self,
        query: str | list[float] | None,
        *,
        top_k: int = 5,
        filter: dict | None = None,
    ) -> list[RetrievalResult]:
        top_k = check_top_k(top_k)
        if isinstance(query, str):
            if self._embedder is None:
                return []
            query = await self._embedder.embed(query)
        if query is None:
            return []
        where, exact = _where(filter)
        include = ["documents", "metadatas", "embeddings"]
        pages: Iterable[dict] | None = None
        distances = None
        if exact:
            res = self._collection.query(
                query_embeddings=[query], n_results=top_k, where=where, include=[*include, "distances"]
            )
            if len(res["ids"][0]) == top_k:
                pages = [{key: res[key][0] for key in ["ids", *include]}]
                distances = res["distances"][0]
        if pages is None:
            # Read the rows directly: Chroma cannot express part of the filter, or it found fewer rows than
            # asked. Its index is approximate and can miss most matches of a filter.
            pages = self._pages(None, include, where)
        out: list[RetrievalResult] = []
        for page in pages:
            for cid, content, meta, vector in zip(*(page[key] for key in ["ids", *include]), strict=True):
                metadata = without_mark(meta or {})
                doc_id = str(metadata.pop("doc_id", cid))
                if not matches_filter(metadata, filter):
                    continue
                chunk = Chunk(id=str(cid), doc_id=doc_id, content=content or "", metadata=metadata)
                # Computed here because the collection may use another distance, such as Chroma's default L2.
                score = cosine(query, [float(x) for x in vector])
                out.append(RetrievalResult(chunk=chunk, score=score, retrieval_method=_METHOD))
        if distances is not None:
            self._check_distance(out, distances, query)
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:top_k]

    def _check_distance(self, results: list[RetrievalResult], distances: list[float], query: list[float]) -> None:
        """Warn once if this collection's own ranking, which picks the candidates, is not by cosine."""
        if self._warned_about_distance or len(results) != len(distances):
            return
        ranked = all(a.score >= b.score - 1e-4 for a, b in zip(results, results[1:], strict=False))
        if not ranked:
            self._warned_about_distance = True
            _logger.warning(
                "Chroma collection %r does not use cosine distance and its vectors are not unit length, so a "
                "search can miss close matches. Index into a new collection to fix this",
                self._collection.name,
            )

    @property
    def count(self) -> int:
        return int(self._collection.count())
