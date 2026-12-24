"""ragi/fallback -- one switch between fail-soft serving and strict measurement.

Every place that swaps in a weaker component (keyword for semantic, base order for a failed
rerank, ...) calls :func:`fallback`. By default that logs a warning and the caller continues, so
serving survives a provider hiccup. Inside :func:`strict` it raises :class:`FallbackError`, so an
eval can never report a number for a stack that did not actually run.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from ragi.errors import FallbackError

_STRICT: ContextVar[bool] = ContextVar("ragi_strict", default=False)


@contextmanager
def strict(enabled: bool = True) -> Iterator[None]:
    """Make every :func:`fallback` in this context (and the tasks it starts) raise."""
    token = _STRICT.set(enabled)
    try:
        yield
    finally:
        _STRICT.reset(token)


def fallback(logger: logging.Logger, msg: str, *args: object) -> None:
    """Report a degradation: raise in strict mode, else log a warning."""
    if _STRICT.get():
        raise FallbackError(msg % args if args else msg)
    logger.warning(msg, *args)
