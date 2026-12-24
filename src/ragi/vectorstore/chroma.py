"""ragi/vectorstore/chroma -- ChromaDB-backed VectorStore.

Import-gated behind the ``vectorstore-chroma`` extra (``chromadb``). Delegates storage +
ANN to a Chroma collection. The client kind is chosen from ``path``:

- ``path`` is an ``http(s)://`` URL -> ``chromadb.HttpClient(...)`` for that server. Without a port
  the URL default applies (80 / 443, not Chroma's 8000); a path prefix is kept, and
  ``user:password@`` is sent as basic auth. Token auth: chromadb's own ``CHROMA_CLIENT_AUTH_*``.
- ``path`` is a local directory -> ``chromadb.PersistentClient(path=path)`` (on-disk)
- ``path`` is None -> ``chromadb.EphemeralClient()`` (in-process, lost on exit)

Chroma applies the Mongo-style ``where`` metadata filter **natively** at query time using
the same ``$``-operators as :func:`ragi.ingest.filters.matches_filter`, so ``filter``
is forwarded straight through (no post-hoc Python filtering). ``doc_id`` is folded into the
stored metadata on add and lifted back out on search so round-trip identity is preserved.
Chroma returns L2/cosine **distances** (lower = closer); we map to a similarity-like score
via ``1.0 - dist`` for parity with the other backends' higher-is-better convention.
"""

from __future__ import annotations

import base64
import logging
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from ragi.errors import LLMInvalidRequestError
from ragi.types import Chunk, RetrievalResult, check_top_k

if TYPE_CHECKING:
    from ragi.protocols import EmbeddingClient

_logger = logging.getLogger(__name__)
_METHOD = "vectorstore:chroma"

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


class ChromaVectorStore:
    """ChromaDB collection backend (persistent / HTTP / ephemeral)."""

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
        # ragi always supplies embeddings, so the collection needs no embedding function.
        self._collection = client.get_or_create_collection(name=collection, embedding_function=None)
        _require_own_settings(self._collection, collection)

    async def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        to_embed = [c for c in chunks if c.embedding is None]
        if to_embed and self._embedder is not None:
            vectors = await self._embedder.embed_batch([c.content for c in to_embed])
            for c, v in zip(to_embed, vectors, strict=True):
                c.embedding = v
        usable = [c for c in chunks if c.embedding is not None]
        if not usable:
            return
        # Fold doc_id into metadata so it survives the round-trip (Chroma has no
        # first-class doc_id field); we lift it back out on search.
        self._collection.add(
            ids=[c.id for c in usable],
            embeddings=[c.embedding for c in usable],
            documents=[c.content for c in usable],
            metadatas=[{**c.metadata, "doc_id": c.doc_id} for c in usable],
        )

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
        # Chroma's `where` uses the same Mongo-style $-ops as matches_filter, so `filter`
        # forwards directly. None means "no filter".
        res = self._collection.query(
            query_embeddings=[query],
            n_results=top_k,
            where=filter,  # type: ignore[arg-type]
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[RetrievalResult] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=True):
            meta_dict = dict(meta or {})
            doc_id = str(meta_dict.pop("doc_id", cid))
            chunk = Chunk(
                id=str(cid),
                doc_id=doc_id,
                content=doc or "",
                metadata=meta_dict,
            )
            # Chroma returns distances (lower = closer). Convert to similarity-like.
            score = 1.0 - float(dist) if dist is not None else 0.0
            out.append(RetrievalResult(chunk=chunk, score=score, retrieval_method=_METHOD))
        return out

    @property
    def count(self) -> int:
        return int(self._collection.count())
