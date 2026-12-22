"""ragi -- eval-first, agent-agnostic RAG toolkit.

Public API: ``build_pipeline()``, the component registries/decorators, core types,
and the framework-agnostic Protocols. Builtin chunkers/retrievers/parsers
self-register when their modules are imported; call :func:`register_builtins`
(or import the workbench CLI) to load them.
"""

from __future__ import annotations

from ragi.errors import (
    ConfigError,
    EvalError,
    FallbackError,
    LLMError,
    LLMInvalidRequestError,
    RagError,
    RetrievalError,
)
from ragi.fallback import strict
from ragi.registry import (
    ComponentEntry,
    ComponentRegistry,
    augmentation_registry,
    build_pipeline,
    chunker_registry,
    load_custom_components,
    parser_registry,
    register_augmentation,
    register_chunker,
    register_parser,
    register_retriever,
    retriever_registry,
)
from ragi.types import Chunk, Document, RetrievalResult

__version__ = "1.0.1"

_BUILTINS_LOADED = False


def register_builtins() -> None:
    """Import builtin chunkers/retrievers/parsers so their ``@register_*`` decorators fire.

    Idempotent. The workbench CLI calls this automatically; user code may call it too.
    """
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    # Importing these modules executes their module-level @register_* decorators.
    from ragi.ingest import chunker as _chunkers  # noqa: F401
    from ragi.ingest import parsers as _parsers  # noqa: F401
    from ragi.retrieval import augmentation as _augmentations  # noqa: F401
    from ragi.retrieval import rerank as _rerank  # noqa: F401
    from ragi.retrieval import retriever as _retrievers  # noqa: F401
    from ragi.retrieval import rewrite as _rewrite  # noqa: F401

    _BUILTINS_LOADED = True


__all__ = [
    "__version__",
    "register_builtins",
    # types
    "Chunk",
    "Document",
    "RetrievalResult",
    # errors
    "RagError",
    "ConfigError",
    "FallbackError",
    "strict",
    "RetrievalError",
    "EvalError",
    "LLMError",
    "LLMInvalidRequestError",
    # registry
    "ComponentRegistry",
    "ComponentEntry",
    "chunker_registry",
    "retriever_registry",
    "augmentation_registry",
    "parser_registry",
    "register_chunker",
    "register_retriever",
    "register_augmentation",
    "register_parser",
    "build_pipeline",
    "load_custom_components",
]
