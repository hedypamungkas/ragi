"""ragi/vectorstore/pgvector -- Postgres + pgvector-backed VectorStore.

Import-gated behind the ``vectorstore-pgvector`` extra (``psycopg`` 3). Uses the
``<=>`` cosine-distance operator from the ``vector`` extension. Requires a running
Postgres with ``vector`` installed.

Notes
-----
- The connection is **synchronous** (``psycopg.connect``); calls block the event loop.
  Wrap ``add``/``search`` in ``asyncio.to_thread`` at a higher layer if you need
  non-blocking behavior.
- ``CREATE EXTENSION vector`` is best-effort: it typically needs superuser, so if the
  ``dsn`` role lacks the privilege the call is swallowed with a warning and the operator
  is expected to install the extension out-of-band.
- The ``vector`` Python adapter (``pgvector.psycopg``) is **not** required: embeddings
  are serialized to pgvector's text literal form (``[1.0,2.0,...]``) and cast with
  ``::vector`` on the server side, which works with a plain psycopg3 install.
- ``filter`` becomes a WHERE clause on the jsonb ``metadata`` with the semantics of
  :func:`ragi.ingest.filters.matches_filter`.
- A table created by ragi gets an HNSW index, which is approximate. Filtered searches scan the table
  instead, so they are exact. Tables from earlier versions have no index until ``create_index()`` is called.
"""

from __future__ import annotations

import json
import logging
import math
from typing import TYPE_CHECKING

from ragi.errors import LLMInvalidRequestError
from ragi.types import Chunk, RetrievalResult, check_top_k
from ragi.vectorstore._base import CORPUS_KEY, HASH_KEY, BaseVectorStore, Mark, StoredRow, without_mark

if TYPE_CHECKING:
    from ragi.protocols import EmbeddingClient

_logger = logging.getLogger(__name__)
_METHOD = "vectorstore:pgvector"

try:
    import psycopg  # type: ignore[import-not-found]

    _HAS_PSYCOPG = True
except ImportError:  # pragma: no cover - exercised via the construct-time gate
    psycopg = None  # type: ignore[assignment]
    _HAS_PSYCOPG = False


_INSTALL_HINT = "pip install 'ragi[vectorstore-pgvector]'"

# SQL comparison operator by Mongo-style $op (mirrors filters._cmp).
_SQL_OP = {"$gte": ">=", "$gt": ">", "$lte": "<=", "$lt": "<"}

_MAX_INDEX_DIM = 2000  # pgvector's HNSW limits
_MAX_EF_SEARCH = 1000


def _require_psycopg() -> None:
    if not _HAS_PSYCOPG:
        raise LLMInvalidRequestError(f"(vectorstore-pgvector) psycopg required: {_INSTALL_HINT}")


def _vec_str(vec: list[float]) -> str:
    """pgvector text literal: ``[1.0,2.0,3.0]``. Accepted by ``::vector`` on the server."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


class PgvectorStore(BaseVectorStore):
    """Postgres + pgvector backend (sync psycopg3 connection)."""

    def __init__(
        self,
        embedder: EmbeddingClient | None = None,
        dsn: str | None = None,
        table: str = "ragi_chunks",
    ):
        _require_psycopg()
        if not dsn:
            raise LLMInvalidRequestError("(vectorstore-pgvector) dsn is required")
        self._embedder = embedder
        self._dsn = dsn
        # ``table`` is operator-supplied config (not user input) -- it cannot be
        # parameterized in psycopg, so it is interpolated verbatim. Same trust posture
        # as the DSN itself.
        self._table = table
        self._conn = psycopg.connect(dsn)  # type: ignore[union-attr]
        # Best-effort: CREATE EXTENSION typically needs superuser. Degrade + document.
        try:
            with self._conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self._conn.commit()
        except Exception as exc:  # pragma: no cover - permission-dependent
            _logger.warning(
                "pgvector: CREATE EXTENSION vector failed (%s); install it out-of-band if the role lacks privilege",
                exc,
            )
            self._conn.rollback()
        self._dim = self._table_dim()  # None: created on the first add, when the dimension is known

    def _table_dim(self) -> int | None:
        """The dimension of an existing table's vectors, or ``None`` when there is no table."""
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid = to_regclass(%s) AND attname = 'embedding'",
                (self._table,),
            )
            row = cur.fetchone()
        return int(row[0]) if row else None

    def _create_table(self, dim: int) -> None:
        with self._conn.transaction(), self._conn.cursor() as cur:
            # IF NOT EXISTS still fails when two processes create the table at the same moment.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"ragi {self._table}",))
            cur.execute(
                f"CREATE TABLE IF NOT EXISTS {self._table} ("
                "id text PRIMARY KEY, "
                "doc_id text, "
                "content text, "
                "metadata jsonb, "
                f"embedding vector({dim})"
                ")"
            )
        self._dim = dim
        self.create_index()

    def create_index(self) -> None:
        """Add an HNSW index, unless the table has one. Runs by itself for a table ragi creates.

        Call it once for a table from an earlier version. It blocks writes while it builds.
        """
        if self._dim is None or self._dim > _MAX_INDEX_DIM:
            _logger.info(
                "pgvector: no index for %s dimensions (limit %d); searches scan the table", self._dim, _MAX_INDEX_DIM
            )
            return
        try:
            with self._conn.transaction(), self._conn.cursor() as cur:
                cur.execute(f"LOCK TABLE {self._table} IN SHARE ROW EXCLUSIVE MODE")  # one process at a time
                cur.execute(
                    "SELECT 1 FROM pg_index WHERE indrelid = to_regclass(%s) AND indisvalid AND indpred IS NULL "
                    "AND pg_get_indexdef(indexrelid) ~ 'USING hnsw \\(embedding [^ ]*vector_cosine_ops\\)'",
                    (self._table,),
                )
                if cur.fetchone():
                    return
                cur.execute(f"CREATE INDEX ON {self._table} USING hnsw (embedding vector_cosine_ops)")
        except psycopg.Error as exc:  # type: ignore[union-attr]  # pgvector before 0.5 has no HNSW
            _logger.warning("pgvector: could not create an index (%s); searches scan the table", exc)

    def _stored(self, ids: list[str] | None) -> dict[str, StoredRow]:
        if self._dim is None:  # another process may have created the table since this store was opened
            self._dim = self._table_dim()
        if self._dim is None:
            return {}
        sql = (
            f"SELECT id, metadata->>'{HASH_KEY}', metadata->>'{CORPUS_KEY}', CASE WHEN metadata->>'{HASH_KEY}' IS NULL THEN content END "
            f"FROM {self._table}"
        )
        with self._conn.transaction(), self._conn.cursor() as cur:
            if ids is None:
                cur.execute(sql)
            else:
                cur.execute(sql + " WHERE id = ANY(%s)", (ids,))
            return {cid: StoredRow(Mark(digest, corpus), content) for cid, digest, corpus, content in cur}

    def _write(self, chunks: list[Chunk], marks: list[Mark]) -> None:
        if self._dim is None:
            self._create_table(len(chunks[0].embedding))  # type: ignore[arg-type]
        rows = [
            (
                c.id,
                c.doc_id,
                c.content,
                json.dumps({**without_mark(c.metadata), **mark.as_metadata()}),
                _vec_str(c.embedding),
            )  # type: ignore[arg-type]
            for c, mark in zip(chunks, marks, strict=True)
        ]
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self._table} "
                "(id, doc_id, content, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector) "
                "ON CONFLICT (id) DO UPDATE SET "
                "doc_id = EXCLUDED.doc_id, "
                "content = EXCLUDED.content, "
                "metadata = EXCLUDED.metadata, "
                "embedding = EXCLUDED.embedding",
                rows,
            )

    def _delete(self, ids: list[str]) -> None:
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self._table} WHERE id = ANY(%s)", (ids,))

    @staticmethod
    def _render_filter(filter: dict | None) -> tuple[str, list]:
        """Render a Mongo-style filter as a WHERE clause + params, like ``matches_filter``.

        Values are compared as jsonb, so numbers compare as numbers and never match text.
        """
        clauses: list[str] = []
        params: list = []

        def equals(field: str, value: object) -> str:
            params.extend([field, json.dumps(value, default=str)])
            sql = "metadata->%s::text = %s::jsonb"
            if value is None:  # a missing field also counts as None
                params.append(field)
                return f"({sql} OR metadata->%s::text IS NULL)"
            return sql

        for field, clause in (filter or {}).items():
            for op, value in clause.items() if isinstance(clause, dict) else [("$eq", clause)]:
                if op == "$eq" and not isinstance(clause, dict):
                    clauses.append(equals(field, value))
                elif op == "$in" and value:
                    clauses.append("(" + " OR ".join([equals(field, v) for v in value]) + ")")
                elif op in _SQL_OP and isinstance(value, str):
                    clauses.append(
                        "(jsonb_typeof(metadata->%s::text) = 'string' "
                        f'AND (metadata->>%s::text) COLLATE "C" {_SQL_OP[op]} %s)'
                    )
                    params.extend([field, field, value])
                elif op in _SQL_OP and isinstance(value, (int, float)):
                    clauses.append(
                        f"(jsonb_typeof(metadata->%s::text) = 'number' AND metadata->%s::text {_SQL_OP[op]} %s::jsonb)"
                    )
                    params.extend([field, field, json.dumps(value)])
                else:
                    clauses.append("FALSE")  # empty $in, unknown operator or a type that has no order
        return (" AND ".join(clauses), params)

    async def search(
        self,
        query: str | list[float] | None,
        *,
        top_k: int = 5,
        filter: dict | None = None,
    ) -> list[RetrievalResult]:
        top_k = check_top_k(top_k)
        if self._dim is None:
            return []  # nothing indexed yet (table not created)
        if isinstance(query, str):
            if self._embedder is None:
                return []
            query = await self._embedder.embed(query)
        if query is None:
            return []
        where_sql, where_params = self._render_filter(filter)
        where_clause = f"WHERE {where_sql}" if where_sql else ""
        sql = (
            f"SELECT id, doc_id, content, metadata, "
            f"embedding <=> %s::vector AS dist "
            f"FROM {self._table} {where_clause} "
            f"ORDER BY dist LIMIT %s"
        )
        # param order: query vector, then WHERE params, then LIMIT
        params: list = [_vec_str(query), *where_params, top_k]
        with self._conn.transaction(), self._conn.cursor() as cur:
            if where_clause or top_k > _MAX_EF_SEARCH:
                # The index would look at a limited number of rows before the filter and return too few.
                cur.execute("SET LOCAL enable_indexscan = off")
            else:
                cur.execute(f"SET LOCAL hnsw.ef_search = {max(top_k, 100)}")
            cur.execute(sql, params)
            rows = cur.fetchall()
        out: list[RetrievalResult] = []
        for row in rows:
            cid, doc_id, content, meta_json, dist = row
            if isinstance(meta_json, str):
                metadata = json.loads(meta_json)
            elif meta_json is None:
                metadata = {}
            else:
                # psycopg3 returns jsonb as a Python object directly when adapted
                metadata = dict(meta_json)
            metadata = without_mark(metadata)
            # cosine distance <=> in [0, 2]; similarity = 1 - dist (higher is better)
            score = 0.0 if dist is None or math.isnan(dist) else 1.0 - float(dist)  # NaN: a zero vector
            out.append(
                RetrievalResult(
                    chunk=Chunk(
                        id=str(cid),
                        doc_id=str(doc_id or cid),
                        content=content or "",
                        metadata=metadata,
                    ),
                    score=score,
                    retrieval_method=_METHOD,
                )
            )
        return out

    @property
    def count(self) -> int:
        if self._dim is None:
            return 0  # table not created yet
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self._table}")
            row = cur.fetchone()
        return int(row[0]) if row else 0
