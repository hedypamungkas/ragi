"""ragi/embeddings/_batch -- split texts into provider-sized embedding requests."""

from __future__ import annotations

from collections.abc import Iterator

#: Conservative against OpenAI-compatible limits on inputs and total tokens per request.
MAX_BATCH_TEXTS = 128
MAX_BATCH_CHARS = 200_000


def iter_batches(texts: list[str]) -> Iterator[list[str]]:
    """Yield ``texts`` in order, bounded by count and characters (one oversized text goes alone)."""
    batch: list[str] = []
    size = 0
    for text in texts:
        if batch and (len(batch) >= MAX_BATCH_TEXTS or size + len(text) > MAX_BATCH_CHARS):
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += len(text)
    if batch:
        yield batch
