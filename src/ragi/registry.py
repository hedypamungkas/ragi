"""ragi/registry -- decorator-based component registry + build_pipeline().

Lifted from koboi/rag/registry.py and decoupled: zero ``koboi.*`` imports. The
``ComponentRegistry`` introspects a class ``__init__`` to map YAML config keys to
kwargs (with ``config_aliases``), and an ``inject`` list wires named dependencies
(e.g. ``inject=["embedder"]`` for semantic retrievers). ~200 LOC of pure stdlib.

``build_pipeline()`` composes chunker + retriever from config. v0.1 composes lexical
retrievers only; v0.2 will layer rerank + augmentation + rewrite on top.
"""

from __future__ import annotations

import difflib
import importlib
import inspect
import logging
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ragi.ingest.chunker import BaseChunker
    from ragi.protocols import ChatClient, EmbeddingClient
    from ragi.retrieval.retriever import BaseRetriever
    from ragi.types import Chunk

from ragi.fallback import fallback, strict
from ragi.provenance import PipelineInfo, hash_corpus, recorded_config

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Generic component registry
# ---------------------------------------------------------------------------


class ComponentEntry:
    """Metadata for a registered component."""

    __slots__ = ("cls", "parameters", "description", "config_aliases", "inject")

    def __init__(
        self,
        cls: type,
        parameters: dict[str, dict[str, Any]],
        description: str = "",
        config_aliases: dict[str, str] | None = None,
        inject: list[str] | None = None,
    ):
        self.cls = cls
        self.parameters = parameters
        self.description = description
        self.config_aliases = config_aliases or {}
        self.inject = inject or []


class ComponentRegistry:
    """Generic registry for swappable components (chunkers, retrievers, parsers, ...)."""

    def __init__(self, component_type: str) -> None:
        self._component_type = component_type
        self._entries: dict[str, ComponentEntry] = {}

    def register(
        self,
        name: str,
        cls: type,
        *,
        description: str = "",
        config_aliases: dict[str, str] | None = None,
        inject: list[str] | None = None,
    ) -> None:
        params = _extract_parameters(cls)
        if config_aliases:
            valid_params = set(params.keys())
            for yaml_key, param_name in config_aliases.items():
                if param_name not in valid_params:
                    raise ValueError(
                        f"config_aliases maps '{yaml_key}' to '{param_name}', "
                        f"but {cls.__name__}.__init__ has no such parameter. "
                        f"Available: {sorted(valid_params)}"
                    )
        self._entries[name] = ComponentEntry(
            cls=cls,
            parameters=params,
            description=description,
            config_aliases=config_aliases,
            inject=inject,
        )

    def get(self, name: str) -> ComponentEntry | None:
        return self._entries.get(name)

    def list_available(self) -> list[str]:
        return sorted(self._entries.keys())

    def clear(self) -> None:
        self._entries.clear()


def _extract_parameters(cls: type) -> dict[str, dict[str, Any]]:
    """Extract constructor parameters via introspection.

    Returns ``{param_name: {"default": ..., "annotation": ...}}``. Skips ``self``
    and ``*args``/``**kwargs``.
    """
    sig = inspect.signature(cls.__init__)  # type: ignore[misc]
    params: dict[str, dict[str, Any]] = {}
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        entry: dict[str, Any] = {}
        if param.default is not inspect.Parameter.empty:
            entry["default"] = param.default
        if param.annotation is not inspect.Parameter.empty:
            entry["annotation"] = param.annotation
        params[name] = entry
    return params


# ---------------------------------------------------------------------------
# Module-level registries
# ---------------------------------------------------------------------------

chunker_registry = ComponentRegistry("chunker")
retriever_registry = ComponentRegistry("retriever")
augmentation_registry = ComponentRegistry("augmentation")  # v0.2 seam (unused in v0.1 build)
parser_registry = ComponentRegistry("parser")


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------


def register_chunker(
    name: str,
    description: str = "",
    *,
    config_aliases: dict[str, str] | None = None,
    inject: list[str] | None = None,
):
    def decorator(cls: type) -> type:
        chunker_registry.register(name, cls, description=description, config_aliases=config_aliases, inject=inject)
        return cls

    return decorator


def register_retriever(name: str, description: str = "", *, inject: list[str] | None = None):
    def decorator(cls: type) -> type:
        retriever_registry.register(name, cls, description=description, inject=inject)
        return cls

    return decorator


def register_augmentation(name: str, description: str = ""):
    def decorator(cls: type) -> type:
        augmentation_registry.register(name, cls, description=description)
        return cls

    return decorator


def register_parser(name: str, description: str = ""):
    def decorator(cls: type) -> type:
        parser_registry.register(name, cls, description=description)
        return cls

    return decorator


# ---------------------------------------------------------------------------
# Component builders
# ---------------------------------------------------------------------------


def _build_chunker(conf: dict[str, Any], embedder: EmbeddingClient | None = None) -> BaseChunker:
    chunker_name = conf.get("chunker", "paragraph")
    entry = chunker_registry.get(chunker_name)
    if entry is None:
        fallback(
            _logger,
            "Unknown chunker '%s', falling back to 'paragraph'. Available: %s",
            chunker_name,
            chunker_registry.list_available(),
        )
        entry = chunker_registry.get("paragraph")
        if entry is None:
            raise ValueError("No chunkers registered")
    kwargs = _resolve_kwargs(entry, conf)
    if "embedder" in entry.inject:
        kwargs["embedder"] = embedder
    return entry.cls(**kwargs)


def _build_retriever(
    chunks: list[Chunk],
    conf: dict[str, Any],
    *,
    embedder: EmbeddingClient | None = None,
) -> BaseRetriever:
    retriever_name = conf.get("retriever", "keyword")
    entry = retriever_registry.get(retriever_name)
    if entry is None:
        fallback(
            _logger,
            "Unknown retriever '%s', falling back to 'keyword'. Available: %s",
            retriever_name,
            retriever_registry.list_available(),
        )
        entry = retriever_registry.get("keyword")
        if entry is None:
            raise ValueError("No retrievers registered")

    kwargs = _resolve_kwargs(entry, conf)
    kwargs["chunks"] = chunks
    if "embedder" in entry.inject:
        kwargs["embedder"] = embedder
    return entry.cls(**kwargs)


def _resolve_kwargs(entry: ComponentEntry, conf: dict[str, Any]) -> dict[str, Any]:
    """Resolve constructor kwargs from config using entry metadata + config_aliases."""
    config_aliases = entry.config_aliases
    kwargs: dict[str, Any] = {}
    for param_name in entry.parameters:
        yaml_key = param_name
        for yk, pn in config_aliases.items():
            if pn == param_name:
                yaml_key = yk
                break
        if yaml_key in conf:
            kwargs[param_name] = conf[yaml_key]
        elif "default" in entry.parameters[param_name]:
            kwargs[param_name] = entry.parameters[param_name]["default"]
    return kwargs


def _report_no_text(entry: Any, name: str, data: bytes, source_format: str | None) -> None:
    """Say why a document adds nothing to the corpus, unless the parser already did."""
    from pathlib import Path

    from ragi.ingest.parsers import _EXT_TO_FORMAT

    if source_format in ("missing-parser", "binary-parse-error"):
        return
    options = entry if isinstance(entry, dict) else {"path": entry}
    if (
        source_format == "binary"
        and Path(name).suffix.lower() not in _EXT_TO_FORMAT
        and (options.get("source") or "file").lower() in ("file", "local", "s3")
        and not Path(options.get("path") or "").is_file()
    ):  # found while scanning a folder, such as an image next to the documents; not asked for by name
        _logger.warning("RAG: skipping %s: not a document type ragi can read", name)
        return
    fallback(_logger, "RAG: no text found in %s (source_format=%s), e.g. a scanned PDF", name, source_format)


def _load_documents(
    conf: dict[str, Any], embedder: EmbeddingClient | None = None, texts: list[str] | None = None
) -> tuple[BaseChunker, list[Chunk]]:
    """Load, parse, and chunk documents from config. Returns ``(chunker, chunks)``.

    Each ``documents[]`` entry selects a source:

    - ``{path: "..."}`` or a bare string -- local file / glob / directory (recursed).
    - ``{source: http, url: "..."}`` (or ``https``) -- fetch over HTTP(S) via httpx.
    - ``{source: s3, ...}`` -- S3/R2 via boto3 (``[rag-cloud]`` extra; raises
      ``LLMInvalidRequestError`` at call time when boto3 is missing).
    - ``{source: firecrawl, url: "..."}`` -- site crawl via httpx (no extra).

    Fetched/loaded bytes are parsed by format via the parser registry; unreadable or
    oversized files are skipped. ``max_document_size_mb`` (default 10) bounds a single doc.
    Each parsed document's text is appended to ``texts`` when given (for the corpus hash).
    """
    import glob as _glob
    from pathlib import Path as PathlibPath

    from ragi.ingest.doc_ids import assign_doc_ids, glob_root
    from ragi.ingest.parsers import dispatch_parser
    from ragi.ingest.sources import (
        DocumentCache,
        fetch_firecrawl_entry,
        fetch_http_entry,
        fetch_s3_entry,
        s3_folder,
    )
    from ragi.types import Document

    chunker = _build_chunker(conf, embedder)
    doc_cache_path = conf.get("document_cache_path")
    doc_cache = DocumentCache(doc_cache_path) if doc_cache_path else None

    seen_files: set[PathlibPath] = set()

    def _new_files(path: str) -> list[tuple[str, PathlibPath]]:
        """Files of ``path`` that no earlier entry listed."""
        files = [(name, fp) for name, fp in _resolve_files(path) if fp.resolve() not in seen_files]
        seen_files.update(fp.resolve() for _, fp in files)
        return files

    def _resolve_files(path: str) -> list[tuple[str, PathlibPath]]:
        """``(name relative to the configured folder, file)`` pairs."""
        if any(ch in path for ch in "*?["):
            matches = sorted(PathlibPath(p) for p in _glob.glob(path, recursive=True) if PathlibPath(p).is_file())
            if not matches:
                fallback(_logger, "RAG glob pattern %r matched no files", path)
            root = glob_root(path)
            return [(f.relative_to(root).as_posix(), f) for f in matches]
        p = PathlibPath(path)
        if p.is_dir():
            matches = sorted(f for f in p.rglob("*") if f.is_file())
            if not matches:
                fallback(_logger, "RAG directory %r contains no files", path)
            return [(f.relative_to(p).as_posix(), f) for f in matches]
        if not p.is_file():
            fallback(_logger, "RAG document path does not exist: %s", path)
        return [(p.name, p)] if p.is_file() else []

    def _resolve_entry(entry: Any):
        """Yield ``(name, origin, bytes)``: the name becomes the document ID, the origin tells equal names apart."""
        if isinstance(entry, str):
            for name, fp in _new_files(entry):
                try:
                    yield name, f"file {fp.as_posix()}", fp.read_bytes()
                except OSError as exc:
                    fallback(_logger, "RAG: skipping unreadable file %s: %s", fp, exc)
            return
        if not isinstance(entry, dict):
            return
        source = (entry.get("source") or "file").lower()
        if source in ("file", "local"):
            path = entry.get("path", "")
            if path:
                for name, fp in _new_files(path):
                    try:
                        yield name, f"file {fp.as_posix()}", fp.read_bytes()
                    except OSError as exc:
                        fallback(_logger, "RAG: skipping unreadable file %s: %s", fp, exc)
            return
        # Route on the EXPLICIT source so a realistic firecrawl/s3 entry (which carries
        # a ``url``) reaches its own fetcher instead of the generic HTTP one. (Previously
        # the predicate was ``source == "http" or "url" in entry``, which misrouted any
        # url-bearing firecrawl/s3 entry to the HTTP fetcher before its branch ran.)
        if source in ("http", "https"):
            for name, data in fetch_http_entry(entry, doc_cache, max_bytes=max_bytes):
                yield name, f"http {entry.get('url')}", data
            return
        if source == "s3":
            place = f"s3 {entry.get('endpoint_url')} {entry.get('bucket')} {s3_folder(entry)}"
            for name, data in fetch_s3_entry(entry, doc_cache, max_bytes=max_bytes):
                yield name, place + name, data
            return
        if source == "firecrawl":
            for name, data in fetch_firecrawl_entry(entry, doc_cache):
                yield name, f"firecrawl {entry.get('url')} {name}", data
            return
        fallback(_logger, "Unknown/unsupported document source %r; skipping", source)

    max_mb = int(conf.get("max_document_size_mb", 10))
    max_bytes = max_mb * 1024 * 1024
    loaded: dict[tuple[str, bytes], tuple[str, str, dict]] = {}  # one per origin and content
    for entry in conf.get("documents", []):
        fmt_hint = entry.get("format") if isinstance(entry, dict) else None
        for name, origin, data in _resolve_entry(entry):
            if len(data) > max_bytes:
                fallback(_logger, "Skipping %s: %d bytes exceeds max_document_size_mb=%d", name, len(data), max_mb)
                continue
            if (origin, data) in loaded:
                continue  # the same document listed twice
            if not data.strip():
                _logger.info("RAG: skipping empty file %s", name)
                continue
            text, meta = dispatch_parser(name, data, format_hint=fmt_hint)
            if not text or not text.strip():
                _report_no_text(entry, name, data, meta.get("source_format"))
                continue
            loaded[origin, data] = (name, text, meta)
            if texts is not None:
                texts.append(text)

    all_chunks: list[Chunk] = []
    doc_ids = assign_doc_ids([(name, origin) for (origin, _), (name, _, _) in loaded.items()])
    for doc_id, (name, text, meta) in zip(doc_ids, loaded.values(), strict=True):
        stem = PathlibPath(name).stem or name
        doc = Document(id=doc_id, title=stem, content=text, metadata={"source": stem, **meta})
        for chunk in chunker.chunk(doc):
            chunk.metadata["source"] = stem
            if doc_id != stem:
                chunk.metadata["source_path"] = doc_id
            if meta.get("source_format"):
                chunk.metadata["source_format"] = meta["source_format"]
            all_chunks.append(chunk)

    return chunker, all_chunks


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


# Keys read by the builder itself; component options come from the constructors in the registries.
_TOP_LEVEL_KEYS = {
    *("enabled", "chunker", "retriever", "documents", "custom_modules", "top_k"),
    *("document_cache_path", "max_document_size_mb", "query_rewrite", "hyde"),
}
_SECTION_KEYS = {
    "embedder": {"provider", "model", "base_url", "dimensions", "timeout", "api_key_env"},
    "chat": {"provider", "model", "base_url", "timeout", "api_key_env", "temperature", "reasoning_effort"},
    "rerank": {"provider", "model", "base_url", "api_key", "timeout", "fetch_multiplier", "score_threshold"},
    "rewrite": {"query_cache_size", "fallback_to_raw"},
    "vectorstore": {"backend", "dim", "collection", "path", "dsn", "table", "sync", "replace_unmarked"},
}


def _embedder_user(conf: dict[str, Any]) -> str | None:
    """Name the selected component that needs an embedder, or ``None`` for a lexical stack."""
    if conf.get("retriever") == "vectorstore":
        return "retriever 'vectorstore'"
    for kind, registry in (("retriever", retriever_registry), ("chunker", chunker_registry)):
        entry = registry.get(conf.get(kind, ""))
        if entry is not None and "embedder" in entry.inject:
            return f"{kind} '{conf[kind]}'"
    return None


def _check_config(conf: dict[str, Any]) -> None:
    """Report keys nothing reads (usually typos). An option of an unselected component is fine."""
    known = _TOP_LEVEL_KEYS | set(_SECTION_KEYS)
    for registry in (chunker_registry, retriever_registry):
        for name in registry.list_available():
            entry = registry.get(name)
            renamed = set(entry.config_aliases.values())
            known |= (set(entry.parameters) - renamed - set(entry.inject) - {"chunks"}) | set(entry.config_aliases)
    _check_keys("config", conf, known)
    for section, keys in _SECTION_KEYS.items():
        value = conf.get(section)
        if isinstance(value, dict):
            _check_keys(section, value, keys)
        elif value:
            fallback(_logger, "'%s' must be a mapping, got %s; ignoring it", section, type(value).__name__)


def _check_keys(where: str, conf: dict[str, Any], known: set[str]) -> None:
    for key in sorted(set(conf) - known, key=str):
        close = difflib.get_close_matches(str(key), known, n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        fallback(_logger, "Unknown key '%s' in %s is ignored.%s", key, where, hint)


def build_pipeline(
    conf: dict[str, Any],
    *,
    embedder: EmbeddingClient | None = None,
    chat_client: ChatClient | None = None,
) -> BaseRetriever | None:
    """Build a retrieval pipeline from config: load docs -> chunk -> retriever (+ stage wrappers).

    Composes, in order: base retriever (keyword/bm25/semantic/hybrid) -> optional
    ``RewritingRetriever`` wrapper (``query_rewrite``/``hyde``, OUTSIDE so it rewrites the
    query before the rerank stage over-fetches) -> optional ``CrossEncoderReranker`` wrapper
    (``rerank`` dict). Returns the (possibly wrapped) retriever, or ``None`` if disabled /
    no documents. ``embedder`` is injected into semantic/hybrid retrievers; ``chat_client``
    into the rewriter. When not passed, they are built from the config's ``embedder:`` and
    ``chat:`` sections. Inside :func:`ragi.strict` a fallback raises instead of degrading.
    Augmentation is a separate agent seam -- NOT composed here (callers
    wrap the returned retriever in an ``AugmentationStrategy`` for agent integration).
    """
    if not conf or not conf.get("enabled", True):
        return None

    from ragi.chat.openai import build_chat_client
    from ragi.embeddings.openai import build_embedder

    load_custom_components(conf.get("custom_modules") or [])
    _check_config(conf)
    if embedder is None and (user := _embedder_user(conf)):
        embedder = build_embedder(conf.get("embedder"))
        if embedder is None:
            fallback(_logger, "%s needs an embedder: add an 'embedder:' section or pass embedder=", user)
    if chat_client is None and (conf.get("query_rewrite") or conf.get("hyde")):
        chat_client = build_chat_client(conf.get("chat"))

    texts: list[str] = []
    store_conf = (conf.get("vectorstore") or {}) if conf.get("retriever") == "vectorstore" else {}
    sync = store_conf.get("sync") or None
    if sync is not None and not isinstance(sync, str):
        raise ValueError("vectorstore.sync must be a name for this corpus, e.g. 'sync: handbook'")
    if sync and any(
        isinstance(e, dict) and (e.get("source") or "").lower() == "firecrawl" for e in conf.get("documents") or []
    ):
        raise ValueError(
            "vectorstore.sync cannot be used with a firecrawl source: a crawl can return fewer pages than the site "
            "has, and sync would delete the rows of the missing ones"
        )
    # Syncing deletes the rows of missing documents, so a document that cannot be read must stop the build.
    with strict() if sync else nullcontext():
        _, all_chunks = _load_documents(conf, embedder, texts)
    if not all_chunks:
        _logger.warning("RAG enabled but no documents loaded")
        return None

    if conf.get("retriever") == "vectorstore":
        # Composite retriever: build the store from `vectorstore:` config + wrap it.
        # Not registered via the standard registry path (needs a store, not just kwargs).
        from ragi.retrieval.vectorstore_retriever import VectorStoreRetriever
        from ragi.vectorstore import build_store

        store = build_store(store_conf, embedder=embedder)
        retriever = VectorStoreRetriever(
            all_chunks,
            embedder=embedder,
            store=store,
            sync=sync,
            replace_unmarked=store_conf.get("replace_unmarked") is True,
        )
    else:
        retriever = _build_retriever(all_chunks, conf, embedder=embedder)

    # Query-rewrite / HyDE wrapper -- runs BEFORE retrieval, so it sits OUTSIDE the rerank
    # wrapper (rewrite the query, then the rerank-wrapped retriever over-fetches + rescores).
    if conf.get("query_rewrite") or conf.get("hyde"):
        from ragi.retrieval.rewrite import RewritingRetriever

        mode = "hyde" if conf.get("hyde") else "llm"
        retriever = RewritingRetriever(retriever, chat_client=chat_client, mode=mode, config=conf.get("rewrite") or {})

    # Cross-encoder rerank wrapper -- runs AFTER retrieval. ``build_rerank_client`` returns
    # None (with a warning) when the provider lacks an api_key, leaving the base unwrapped.
    rerank_conf = conf.get("rerank")
    if isinstance(rerank_conf, dict):
        from ragi.retrieval.rerank import CrossEncoderReranker, build_rerank_client

        backend = build_rerank_client(rerank_conf)
        if backend is not None:
            retriever = CrossEncoderReranker(
                retriever,
                backend,
                fetch_multiplier=rerank_conf.get("fetch_multiplier", 3),
                score_threshold=rerank_conf.get("score_threshold"),
            )

    retriever.pipeline_info = PipelineInfo(recorded_config(_with_defaults(conf)), hash_corpus(texts))
    return retriever


def _with_defaults(conf: dict[str, Any]) -> dict[str, Any]:
    """``conf`` plus the defaults of the selected components, so a changed default is visible."""
    out = {"chunker": "paragraph", "retriever": "keyword", **conf}
    for kind, registry in (("chunker", chunker_registry), ("retriever", retriever_registry)):
        entry = registry.get(out[kind])
        if entry is None:  # vectorstore, or an unknown name that fell back
            continue
        renamed = {param: key for key, param in entry.config_aliases.items()}
        for param, spec in entry.parameters.items():
            if param not in entry.inject and "default" in spec:
                out.setdefault(renamed.get(param, param), spec["default"])
    from ragi.chat.openai import OpenAIChatClient, resolve_model
    from ragi.embeddings.openai import OpenAIEmbeddingClient

    for section, client in (("embedder", OpenAIEmbeddingClient), ("chat", OpenAIChatClient)):
        if isinstance(conf.get(section), dict):
            defaults = {k: v["default"] for k, v in _extract_parameters(client).items() if "default" in v}
            base_url = os.environ.get("OPENAI_BASE_URL") or None
            out[section] = {"provider": "openai", **defaults, "base_url": base_url, **conf[section]}
    if isinstance(out.get("chat"), dict):
        chat = out["chat"]
        chat["model"], chat["reasoning_effort"] = resolve_model(chat["model"], chat["reasoning_effort"])
    return out


# ---------------------------------------------------------------------------
# Custom module loading (YAML-driven extensibility)
# ---------------------------------------------------------------------------


def load_custom_components(custom_modules: list[str]) -> None:
    """Import modules to trigger their ``@register_*`` decorators.

    Config example::

        custom_modules:
          - my_package.rag.chunkers
    """
    for module_path in custom_modules:
        try:
            importlib.import_module(module_path)
        except ImportError as e:
            fallback(_logger, "Failed to import custom module '%s': %s", module_path, e)
