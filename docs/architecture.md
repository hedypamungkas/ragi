# ragi architecture

**Eval-first, agent-agnostic RAG toolkit.** The closed loop:

```
define -> measure (offline, reproducible) -> iterate -> ship as a portable retrieval contract
```

A tuned retrieval stack is measured against a golden IR set with bootstrap CIs, iterated via
A/B compare, then shipped as a Python lib / MCP server / tool-schema / framework adapter that
**any** agent consumes. Mode A (retrieval-only) runs with **no API key**; Mode B (faithfulness)
needs a chat client.

## The 10-stage pipeline

```
ingest/source -> parse -> chunk -> (embed) -> index -> retrieve -> rerank -> rewrite/HyDE
                                                                     |
                                                          augmentation (agent seam)
                                                                     |
                                                          eval (Mode A/B + 9-dim rubric)
                                                                     |
                                                          export (MCP / tool-schema / adapters)
```

Each stage is a swappable, registered component behind a Protocol.

## Decoupling: Protocols, not inheritance

The lib has **zero `koboi.*` imports** — it's a clean extraction. Framework objects adapt
*without inheritance* via `typing.Protocol`:

- `Retriever.retrieve(query, *, top_k=5, metadata_filter=None)` — the composed retrieval stage. ragi's own
  retrievers also accept both arguments by position and raise `ValueError` when `top_k` is below 1.
- `EmbeddingClient.embed/embed_batch` + `ChatClient.complete` — split from a monolithic LLM
  client so a **lexical-only (BM25) stack needs zero LLM clients** (Mode A runs API-key-free).
- `VectorStore.add/search/count` — pluggable backends (memory/faiss/chroma/pgvector).
  ragi's stores also have `sync` and `delete`. When a document was edited since the index was built:

  | | Chroma | pgvector |
  |---|---|---|
  | `add` (the default) | keeps the old row, and ragi warns | replaces the row |
  | `sync` (`sync: my-docs`) | replaces the row | replaces the row |

  Rows of removed documents stay in both, with a warning, until `sync` or `delete` removes them. `sync`
  needs a name for the corpus and marks its rows with it. It only replaces and deletes rows with that
  mark; `replace_unmarked: true` also replaces and deletes rows without any mark, for example those of
  ragi 1.1.0. It deletes nothing if a document cannot be read or a chunk cannot be embedded.
  The config refuses `sync` with a `firecrawl` source, because a crawl can return fewer pages than the
  site has. If you call `store.sync()` yourself, pass every chunk of the corpus.
- `Reranker` / `Scorer` / `Chunker` / `Parser`.

## Registry + `build_pipeline`

`ComponentRegistry` (`registry.py`) introspects a class `__init__` to map YAML config keys to
kwargs (+ `config_aliases`), and an `inject` list wires named deps (e.g. `inject=["embedder"]`
for semantic retrievers). `@register_chunker/retriever/augmentation/parser` decorators
self-register on import; `register_builtins()` loads them. `build_pipeline(conf)` composes
chunker → retriever → (rerank wrapper) → (rewrite wrapper) from config.

**Wrappers are measurable stages**: `CrossEncoderReranker` + `RewritingRetriever` are
`Retriever`s, so the eval runner measures each stage's lift directly (`compare bm25 vs
bm25+rerank`). Augmentation is a separate agent seam (not auto-composed).

## Eval: Mode A (retrieval) + Mode B (answer)

- **Mode A** (`StandaloneEvalRunner`): drives the `Retriever` directly → IR metrics
  (recall@k / MRR / nDCG / precision / hit) vs golden qrels → seedable bootstrap CI. Zero key.
- **Mode B** (`EndToEndEvalRunner`): retrieve → generate via `ChatClient` → judge
  **faithfulness** (NLI claim-decomposition, not RAGAS) + answer-correctness + abstention.
- **9-dim rubric**: faithfulness 0.18 > ranking 0.17 > correctness 0.13 > … ; a dimension
  **FAILS if its CI lower bound < threshold** (no false greens); infra dims (ingestion/
  robustness/perf) stay NA.
- **Golden sets**: MS MARCO (EN), TyDi-id native (Indonesian, Apache-2.0), bring-your-own.

## Export: ship anywhere

- **MCP server** (`export/mcp.py`, FastMCP): read-only `search` tool over stdio (Claude
  Desktop/Cursor) or Streamable HTTP. SAFE-by-construction.
- **Tool-schema** (`export/toolschema.py`): MCP/OpenAI/Anthropic formats (no deps).
- **Adapters**: LangChain/LlamaIndex `BaseRetriever` + OpenAI/Claude SDK tool-call dispatch.

## Production posture

- **Fail-soft serving** (rerank outages → `rerank:failed(...)`, never silent). Every degradation goes
  through `ragi.fallback.fallback()`, which raises inside `ragi.strict()`; the measuring CLI commands use it.
- **SSRF guard** + **3-layer size cap** on remote sources.
- **CI gates** (`.github/workflows/ci.yml`): ruff/format (HARD) + pytest-cov (ratcheting floor) +
  bandit + pip-audit (HARD) + mypy (SOFT). See `CONTRIBUTING.md`.
