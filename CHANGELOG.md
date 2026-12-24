# Changelog

All notable changes to ragi.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(pre-1.0: minor may include breaking changes).

## [Unreleased]

## [2.0.0] - 2026-12-24

**Read this before upgrading from 1.x:**
- An existing config with `embedder:`, `chat:` or `custom_modules:` can start making paid API calls and
  importing code in `ragi serve` and `build_pipeline()`.
- `top_k` defaults to 5 in every retriever. Pass `top_k=3` to keep the old number of passages.
- Files in subfolders get new document IDs, so an index saved in Chroma or pgvector keeps old rows
  beside the new ones until you use a new collection or `sync`.
- Chroma scores change, so set score thresholds again. nDCG can drop, so run eval baselines again.
- Custom embedders need `embed_batch`.
- The default chat model changes. With your own gateway (`base_url` or `OPENAI_BASE_URL`), name a model.

### Fixed
- **Vector stores behave the same in every backend**, checked by one shared test suite.
  - Chroma scores are cosine similarity. They were computed from an L2 distance. New collections use
    cosine distance; existing ones keep their setting and are scored correctly.
  - Chroma filters with more than one condition no longer fail, and a filter no longer hides matches
    that Chroma's approximate index misses.
  - pgvector compares numbers as numbers. `year >= 1000` used to compare text, so it matched 999.
    A number in a filter no longer matches the same digits stored as text.
  - Adding a chunk twice to the in-memory or FAISS store no longer duplicates it.
  - An existing pgvector table can be searched before anything is added.
  - Several processes can create the same pgvector table at once.
- **Documents with the same file name no longer replace each other in the index** (#7).
  `team_a/notes.md` and `team_b/notes.md` both had the ID `notes`, so one was scored with the other's
  text, a `metadata_filter` could return the wrong one, and citations looked the same.
  - The document ID is now the path relative to the configured folder, glob or S3 prefix, without the
    extension: `team_a/notes`. Files directly in that folder keep their ID.
  - Documents that would still share an ID get their extension added, then a short hash. A warning
    names the ID.
  - `metadata["source"]` is still the file name, so existing filters work. `metadata["source_path"]`
    is added when the ID is different, and citations use it.
  - **If you keep an index in Chroma or pgvector** and have files in subfolders, their old rows stay
    in the store beside the new ones. ragi reports this on the first query and deletes nothing. Use a
    new collection or table, or `sync` (see Added).
  - Golden datasets: `gold_doc` for a file in a subfolder is now `team_a/notes`. Built-in metrics do
    not use it; an eval warns when it finds an old value.
  - Two chunks with the same ID, for example from a custom chunker, raise `ValueError`.
- **Embedding cache is keyed by model** (#10). Comparing two embedding models in one process, or
  switching model with an on-disk cache, silently reused the first model's vectors. On-disk caches
  written by 1.1.0 or earlier are ignored, so the corpus is **re-embedded once** after upgrading.
- **Corpus embedding is batched** (#15): up to 128 texts or 200,000 characters per request instead
  of one request per chunk. `OpenAIEmbeddingClient.embed_batch` applies the same limits.
- A query vector whose dimension differs from the corpus falls back to keyword retrieval with a
  warning; it used to be truncated and scored.
- **`--corpus` and a dataset's `corpus_dir` are honoured** by `ragi eval` / `ragi compare`; both were
  ignored. Precedence: `--corpus`, then the dataset's `corpus_dir` if it exists, then the config's
  `documents`. **`--dataset tydi-id` with an MS MARCO config now searches the TyDi corpus.**
- README quickstart works from a plain `pip install` and is executed in CI. Selecting `msmarco` or
  `tydi-id` before building it now explains how to build it.
- **The CLI can run embedding and rewrite stacks.** It never built an embedder or chat client, so
  `semantic` was scored as keyword, `vectorstore` as 0, and `query_rewrite`/`hyde` as rule-based.
- `chunker: semantic` works from config (it crashed), including `semantic_threshold`.
- The semantic chunker no longer drops text when the embedder returns fewer vectors than sentences.
  Missing vectors are now reported, and raise in `ragi.strict()`.
- `custom_modules:` in a config is loaded, as documented.
- **nDCG counts every gold needle.** The ideal ranking used only the relevant chunks that were
  retrieved, so finding 1 of 2 gold items could score `1.0`. Multi-needle scores will drop; a
  duplicate passage no longer lowers a perfect single-needle score. Repeated needles count once.
- `[Source: ...]` citations resolve in Mode B; `citation_precision` scored them as wrong (#13).
- A one-query `ragi compare` reports a CI of [-1, 1] instead of [0, 1], which could exclude the
  measured difference; synthetic runs no longer leave temp directories behind (#17).
- `config_hash` covers the config, corpus and golden queries; two different BM25 setups used to share
  one hash. **All hashes change.**
- HTTP clients can be reused across `asyncio.run()` calls.

### Changed
- **The default chat model is `gpt-6-luna`** with `reasoning_effort: none`. OpenAI shuts down the old
  default, `gpt-4o-mini`, on 14 January 2027. If you use your own gateway and named no model, ragi now
  asks it for `gpt-6-luna`. To keep the old model, set `model: gpt-4o-mini` under `chat:`, or pass
  `--chat-model gpt-4o-mini` to `ragi eval --mode end_to_end`. Requests to a named model do not change.
- **A document without usable text is reported**, and raises in `ragi.strict()`, which `ragi eval` uses:
  a scanned PDF, a file whose parser fails, or a PDF or DOCX without the `[parsers]` extra. It was
  skipped with an info message, or its raw PDF bytes were indexed. Empty files are still skipped
  quietly, and images or other unsupported files found while scanning a folder only cause a warning.
- Inside `ragi.strict()`, which `ragi eval` and `ragi compare` use, a document that cannot be downloaded
  or read, or is too large, raises `FallbackError` instead of leaving an incomplete corpus.
- **Behaviour change:** every retriever has the same `retrieve()` signature (#16). `top_k` defaults to
  5; it was 3 for `keyword`, `bm25`, `semantic` and `hybrid`, so pass `top_k=3` to keep the old
  number of passages. The rerank, rewrite and vector-store retrievers now accept `top_k` by position.
- **Behaviour change:** a `top_k` below 1 raises `ValueError` in every retriever and vector store
  (#14). `-1` used to return almost the whole corpus.
- **`ragi eval`, `compare` and `ingest` exit 1 instead of measuring a fallback**: missing API key,
  provider failure, unknown component or config key, missing document path. `--allow-fallback`
  restores the old behaviour. `ragi serve` and `build_pipeline()` stay fail-soft.
  - `--mode end_to_end` exits 1 when errors, such as a wrong `--chat-model`, leave a generation metric
    without any score. If only some queries failed, the run counts and the report says how many.
  - `--baseline` names metrics it cannot compare, and says when some baseline cases have no score now.
  - `ragi compare` leaves out queries without a gold passage instead of scoring them 0, like `ragi eval`.
- **`ragi serve` and `build_pipeline()` also act on `embedder:`, `chat:` and `custom_modules:` now.**
  An existing config with these sections can start making paid API calls and importing code. Only use
  config files you trust.
- Semantic/hybrid retrieval calls `embed_batch` on the embedder, which the `EmbeddingClient`
  protocol already required. Custom embedders with only `embed` must add it, and need a
  `cache_key` string to share vectors between instances or persist them to disk.

### Added
- Vector stores have `sync(chunks, corpus=...)` and `delete(ids)`. `sync` replaces edited rows and
  **deletes the rows of removed documents**. Give the corpus a name with `sync: my-docs` under
  `vectorstore:` to run it when the index is built. It is off by default, and ragi then deletes nothing.
  - It only touches rows that an earlier `sync` wrote for the same name. Rows from ragi 1.1.0 or earlier,
    from `add` or from another tool are kept and reported; set `replace_unmarked: true` once to replace
    or delete them.
  - It deletes nothing if a document cannot be read or a chunk cannot be embedded.
  - It cannot be combined with a `firecrawl` source, because a crawl can return fewer pages than the site has.
  - Without `sync`, Chroma keeps the old row of an edited document and reports it; pgvector replaces it.
- Persistent stores embed only new or changed chunks. A different embedding model counts as a change.
- pgvector tables created by ragi get an HNSW index. For an existing table, call `create_index()` once.
- `OpenAIEmbeddingClient(dimensions=...)`.
- `embedder:` and `chat:` config sections (OpenAI-compatible; the key comes from the environment).
- `ragi make-qrels` drafts golden queries from your documents with an LLM, and `ragi review-qrels`
  lets a person accept, edit or reject them. Unreviewed and rejected entries never count as gold.
- `ragi eval --output FILE` writes a JSON run record: resolved config without secrets or file
  locations, corpus and dataset hashes, versions and per-query scores (queries are stored as hashes).
- `ragi eval --baseline FILE [--max-drop X]` exits 1 when a metric drops significantly against a
  record of the same dataset, corpus and settings.
- `temperature` and `reasoning_effort` under `chat:`, and `--chat-temperature` / `--chat-reasoning-effort`
  for `ragi eval --mode end_to_end`. `temperature: null` or `omit` leaves the field out of the request.
- `ragi.strict()` context manager and `ragi.FallbackError`.

### Internal
- CI no longer uploads coverage to Codecov. The 90% limit is still enforced by pytest.
- The `extras` job runs the vector-store tests against real Chroma, FAISS and pgvector.
- CI audits the dependencies of every optional extra. Known advisories without a fixed release are
  listed, with reasons and a review date, in `.github/SECURITY.md`.

## [1.1.0] - 2026-12-24

### Fixed
- **Mode B no longer reports false passes.** Scorers returned a perfect `1.0` when they could not
  measure anything: LLM outage, unparseable judge reply, no reference answer, in-scope query for
  abstention. Such cases are now `na` or `error`; they are left out of the mean/CI and counted in
  the report. **Expect lower or `n/a` scores for affected runs.**
- `ragi-toolkit[mcp]` now requires `mcp>=1.0,<2`. mcp 2.x removed `mcp.server.fastmcp`, so a fresh
  install could not start `ragi serve` (#9). An incompatible SDK is now reported as such instead of
  as missing.
- The MCP `search` tool and the OpenAI/Anthropic adapters now limit `top_k` to 1-50, the range the
  tool schema already advertised. Negative or huge values used to return most of the corpus (#14).
- The Chroma vector store now connects to the server URL in `vectorstore.path`. It used to ignore the
  URL and always connect to `localhost:8000`, so **documents indexed with a server URL may be in a
  Chroma server that was running on that machine, not in the one you configured**. If nothing was
  listening there, indexing failed instead. To check, run this on the machine that ran ragi, with your
  collection name (default `ragi`):
  `python -c "import chromadb; print(chromadb.HttpClient().get_collection('ragi').count())"`.
  Then index again to fill the configured server; ragi does not move or delete the old data.
  A URL without a port now means 80 or 443, so add `:8000` if your server uses Chroma's default.
  Invalid server URLs are rejected.
- `on_the_fly` augmentation no longer wraps its own output when it runs more than once in a turn.
  Repeated calls nested the context, searched with the augmented text and grew the cache without
  limit (#11).

### Security
- HTTP document sources no longer send configured `headers` to another origin after a redirect (#8).
  Only `Accept`, `Accept-Language` and `User-Agent` are kept. A source that needs credentials on
  the redirect target must now be configured with that target's URL.
- HTTP document sources connect to the IP address the SSRF guard validated, so a DNS answer that
  changes between the check and the connection can no longer reach internal services (#12). URLs
  other than `http`/`https` are rejected. Behind an `HTTP(S)_PROXY` the proxy resolves the name, so
  the proxy must block internal targets.
- **Behaviour change:** the SSRF guard now rejects every address that is not globally routable,
  including the shared range 100.64.0.0/10 that some VPNs and clouds use, plus known cloud metadata
  addresses. To keep fetching from a trusted internal server, set the new `RAGI_SSRF_ALLOW`
  environment variable (see `.github/SECURITY.md`). It also permits private ranges that were
  always blocked before, but never link-local or metadata addresses.
- The Chroma vector store refuses a collection whose stored settings name an embedding function that
  ragi did not set, and chromadb 1.0.0 to 1.0.11. Collections made by ragi 1.0.1 keep working. New
  collections store no embedding function, because ragi always supplies the embeddings.

### Changed
- `EvalScore` has a `status` (`ok` / `na` / `error`), and `value` is `None` unless `ok`.
  `MetricSummary` has `n_na` and `n_error`; its `n` counts scored cases only.
- A rubric dimension FAILS when over 10% of its applicable cases errored, and a run with no
  applicable dimension no longer passes.
- Judge replies may be wrapped in a Markdown code fence. Scores must be labelled (or a bare number)
  and within 0-1: `8/10` is an error instead of being clamped to `1.0`.
- A failed correctness judge is an error; the token-overlap fallback is used only with no judge.
- Retrieval metrics are `na` for out-of-scope queries without gold needles (recall counted them as
  `1.0`) and `error` for in-scope ones. `CitationScorer` is `na` when the answer cites nothing.

### Internal
- CI has an `extras` job that installs the optional extras and runs a real MCP client against the
  server. The release workflow runs the test suite before it builds and publishes.
- Pull requests and releases test one Python version (3.12) on macOS instead of four, because macOS
  runners are scarce. A release is not published unless that job passes. All four versions run
  nightly, and Linux still tests every version.

## [1.0.1] - 2026-07-27

### Added
- `ragi --version` flag (top-level argparse `version` action; prints `ragi <version>` and exits
  0). Previously `ragi --version` fell through to the subcommand-required usage error.

### Internal
- Test-hardening pass (PR #6, `worktree-test-hardening-coverage`): +~3000 LOC of new
  unit/integration tests, lifting coverage 63.79% → **94.71%** and the
  `[tool.coverage.report] fail_under` gate 60 → **90**.
- `chunker.py` / `registry.py` / `augmentation.py`: fail-soft paths made observable and
  previously-non-asserting tests tightened — no behavior change for consumers.

> Note: `test_missing_mcp_sdk_raises` and `test_id_without_extra_warns_and_disables` assert on
> the *absence* of optional deps (`[mcp]`, `[indo-nlp]`). They pass in CI (which installs only
> `.[dev]`) but can fail in a venv where those extras ARE installed — environment drift, not a
> regression.

## [1.0.0] - 2026-07-27

### Rebrand — rag-workbench → ragi
**ragi** (sourdough starter; *"Retrieval that rises."*) is the new identity for rag-workbench —
the same mature code (the v0.1–v0.5 feature arc + v1.0 productionization). Import `ragi`,
CLI `ragi` (was `ragwb`), adapter kwarg `ragi_retriever` (was `rwb_retriever`). **PyPI
distribution name: `ragi-toolkit`** (`pip install ragi-toolkit` → `import ragi`) — the bare
`ragi` is blocked by PyPI's confusable-name check (too similar to an existing `ragl`); the
repo, package, CLI, and import all stay `ragi`.
The sourdough metaphor maps the eval-first loop one-to-one: a starter is cultivated (iterate),
measured before you bake (eval-first), makes dough rise (augmentation), and is shared (ship to any agent).

### Productionization (the trust layer — not a feature slice)
- **CI gates** (`.github/workflows/ci.yml`): `ruff check` + `ruff format --check` (HARD) +
  `pytest --cov` (ratcheting floor 60% on the Linux/3.12 cell) + `bandit` + `pip-audit --strict
  --exclude-editable` (HARD) + `mypy` (SOFT, Protocol-heavy code). Matrix py3.10–3.13 ×
  ubuntu/macos. Least-priv permissions, Dependabot (pip + github-actions).
- **Coverage work**: `tests/unit/test_cli.py` (11 tests — lifts `cli.py` 0%→91%); `omit` the
  import-gated backends (faiss/chroma/pgvector + llamaindex — untestable without their deps).
  Total ~64%, gated at 60% (ratcheting).
- **`[tool.*]` config**: `[tool.mypy]` (lenient: `ignore_missing_imports` + `no_strict_optional`),
  `[tool.bandit]` (skip B608 SQL false-positive). `mypy/bandit/pip-audit/build` added to `[dev]`.
- **Release** (`.github/workflows/release.yml`): build sdist+wheel on `v*` tag, then publish to
  PyPI as **`ragi-toolkit`** via OIDC trusted publishing (no stored token; needs a one-time
  trusted-publisher registration on pypi.org).
- **Dev docs**: `CONTRIBUTING.md` (5 local gates + extension recipes) + `.github/SECURITY.md`
  (private-advisory + SLA) + `.github/PULL_REQUEST_TEMPLATE.md` + `.github/dependabot.yml` +
  `docs/architecture.md`.
- **Build verified**: `python -m build` → `ragi_toolkit-1.0.0.{tar.gz,whl}`; console-script
  `ragi` resolves (distribution name `ragi-toolkit` → wheel filename `ragi_toolkit`).

### Notes
- mypy is SOFT by design (Protocol/TYPE_CHECKING noise; koboi itself only stays green via lenient
  config). Promote to HARD once the type-clean backlog burns down.
- Coverage is a ratcheting floor (64% today) — don't lower it; raise it as tests grow. Optional
  backends are `omit`-ed by design (import-gated; Protocol + memory impl prove the contract).

## [0.5.0] - 2026-07-27

### Added — backend-breadth capstone (feature-complete)
- **VectorStore backends** (`vectorstore/`): `InMemoryVectorStore` (always, pure stdlib) +
  `FaissVectorStore` (`[vector-faiss]`) + `ChromaVectorStore` (`[vectorstore-chroma]`) +
  `PgvectorStore` (`[vectorstore-pgvector]`) — the scale path for >100k-chunk corpora. `build_store(config, embedder)`
  factory. Each external backend is import-gated (clear error without its extra).
- **`VectorStoreRetriever`** (`retrieval/vectorstore_retriever.py`) — lazily indexes chunks into a
  store on first `retrieve`; additive (SemanticRetriever untouched). `build_pipeline` gains a
  `retriever: vectorstore` branch.
- **`SemanticChunker`** (`ingest/chunker.py`) — async-aware embedding chunking (greedy sentence merge
  by cosine > threshold); sync `chunk()` + `chunk_async()`. NOT the broken upstream one.
- **s3 + firecrawl sources** (`ingest/sources.py`) — `fetch_s3_entry` (`[rag-cloud]`/boto3, R2 via
  endpoint_url, 3-layer size cap) + `fetch_firecrawl_entry` (httpx, SSRF-guarded seed). Lifted from
  koboi. `_load_documents` dispatches `source: s3|firecrawl`.
- **OpenAI/Claude SDK adapters** (`adapters/openai.py` + `anthropic.py` + `_dispatch.py`) —
  `execute_*_tool_call(retriever, tool_call)` dispatch for non-MCP SDK agents (consume the existing
  `toolschema`; pure stdlib, no SDK dep).
- +15 tests (108 total, ruff clean): vectorstore memory/retriever/pipeline, faiss/chroma/pgvector
  import-gates, semantic chunker (mock embedder), s3 gate, SDK adapters (OpenAI JSON args +
  Anthropic input dict).

### Notes
- **Feature-complete** — all 5 roadmap slices shipped (v0.1 lexical+eval → v0.2 semantic/rerank →
  v0.3 MCP/adapters → v0.4 Mode B faithfulness → v0.5 backends/chunker/sources/SDK). Next: v1.0 polish/release.
- In-session only memory + SemanticChunker + SDK adapters are live-tested; faiss/chroma/pgvector/s3
  are import-gated + documented (real-run commands). The Protocol + memory impl prove the contract.

## [0.4.0] - 2026-07-26

### Added — production-readiness depth (Mode B + full 9-dim rubric + TyDi-id)
- **Mode B end-to-end eval** (`EndToEndEvalRunner`): retrieve → generate via `ChatClient` → judge.
  Answer-quality scorers:
  - `eval/faithfulness.py` — `FaithfulnessScorer` via **NLI claim-decomposition** (decompose →
    batch-NLI → coverage), adapted from koboi's `GroundingGuardrail` — **not RAGAS** (the doc
    indicts RAGAS for gateway multi-gen stalling). 2 side-LLM calls/answer; fail-soft.
  - `eval/generation_scorers.py` — `AnswerCorrectnessScorer` (judge + deterministic substring
    fallback) + `AbstentionScorer` (OOS refusal detection).
  - `eval/mock_chat.py` — `MockChatClient` for zero-key Mode B tests.
- **Full 9-dimension rubric** (`eval/rubric.py`): faithfulness 0.18 / ranking 0.17
  (recall+mrr+ndcg) / correctness 0.13 / abstention 0.09 / noise 0.09 + infra dims
  (ingestion/robustness/perf) NA + confidence (min_n). Weights from the production-readiness doc.
- **TyDi-id native Indonesian baseline** (`scripts/build_id_native_corpus.py` + `resolve_dataset("tydi-id")`):
  natively-collected (NOT translated) — closes the translation-inflation caveat. Apache-2.0 qrels.
- **`chat/openai.py`** — `OpenAIChatClient` (OpenAI-compatible gateway) for Mode B. CLI
  `ragi eval --mode retrieval|end_to_end` (+ `--chat-model`).
- +22 tests (97 total, ruff clean): faithfulness claim-decomp + normalization + fail-soft,
  correctness judge/fallback, abstention, end-to-end Mode B over synthetic, 9-dim rubric weights,
  TyDi-id loader.

### Notes
- Mode B needs `OPENAI_API_KEY` (live); mock-based tests cover the wiring. Documented:
  `OPENAI_API_KEY=... ragi eval configs/bm25_rerank.yaml --dataset msmarco --mode end_to_end -n 120`
  → full 9-dim report with live faithfulness/correctness.
- Native-ID BM25 recall@10 = **0.967** [0.867, 1.000] on TyDi-id (n=30) — the caveat-free ID baseline.
- Noise/ingestion/robustness/perf dims stay NA (need a noise fixture / infra harness — fast-follow).
- faiss + SemanticChunker deferred to v0.5 (backend-breadth slice).

## [0.3.0] - 2026-07-26

### Added — ship as a portable retrieval contract
- **MCP server** (`export/mcp.py`, `[mcp]` extra): expose a tuned Retriever as a read-only
  `search` tool via the official `mcp` SDK (FastMCP) — stdio (Claude Desktop/Cursor) +
  Streamable HTTP. SAFE-by-construction (only a read tool → no risk gate). `ragi serve
  <config> --transport stdio|http`. Returns deterministic markdown with `[Source:]` citations.
- **Tool-schema generator** (`export/toolschema.py`, no deps): `search_tool_schema()` +
  `to_mcp` / `to_openai` / `to_anthropic` → wire the `search` tool into OpenAI function-calling
  or Claude `tool_use` directly. `ragi export-tool-schema --format ...`.
- **Framework adapters**: `adapters/langchain.py` (`LangChainRetrieverAdapter`,
  `[adapters-langchain]`, sync + async) + `adapters/llamaindex.py` (`[adapters-llamaindex]`,
  import-gated).
- +9 tests (75 total, ruff clean): toolschema shape (no dep), a **real `mcp` client→server
  stdio round-trip** (protocol-compatible with Claude Desktop by construction), langchain
  adapter invoke/ainvoke, llamaindex import-gate.

### Notes
- `mcp` SDK validated at 1.28.1; langchain-core 1.4.9 still uses the v0
  `_get_relevant_documents` contract (both sync + async paths implemented).
- `ragi serve` does not wire an embedder (v0.3) → semantic/hybrid configs degrade to keyword
  over MCP; lexical + rerank configs serve directly. HTTP transport is localhost/no-auth
  (production remote needs a Bearer reverse-proxy, documented).
- llama-index is heavy and not installed in CI → the LlamaIndex adapter is import-gate-tested
  only; validate with `pip install 'ragi-toolkit[adapters-llamaindex]'` when adopting.

## [0.2.0] - 2026-07-26

### Added — "beats the baseline" stages
- **Embedding-based retrieval**: `SemanticRetriever` (cosine) + `HybridRetriever` (RRF k=60) via
  an `EmbeddingClient` Protocol (split from koboi's monolithic `LLMClient`). Degrade-to-keyword
  when no embedder / embed returns None.
- **`embeddings/`**: `OpenAIEmbeddingClient` (httpx via `_internal/http`, fail-soft), the lifted
  `_EmbeddingIndexCache` (content-hash process singleton + JSON disk persistence), and a
  `MockEmbeddingClient` (bag-of-words) for offline tests.
- **Cross-encoder rerank** (`retrieval/rerank.py`): `JinaRerankBackend`/`CohereRerankBackend`
  (HTTP) + `LocalBGERerankBackend` (`[rerank-local]`) + `CrossEncoderReranker` wrapper (over-fetch
  × `fetch_multiplier`, rescore, **fail-soft** → `rerank:failed(...)` stamp on outage; success
  stamps `rerank:<provider>(<base>)`). `build_rerank_client` with `JINA_API_KEY`/`COHERE_API_KEY`
  env-var fallback.
- **Query rewrite / HyDE** (`retrieval/rewrite.py`): `QueryRewriter` (rule + LLM + HyDE via
  `ChatClient`) + a new `RewritingRetriever` **Retriever wrapper** (a measurable stage — koboi
  buried rewrite inside the augmentation).
- **Augmentation seam** (`retrieval/augmentation.py`): `AugmentationStrategy` (the 2-method agent
  boundary) + `InMemory`/`OnTheFly` with `[i] [Source: x]` citations + `ABSTENTION_MARKER`.
  Rewrite removed from here (moved to the wrapper) to avoid double-rewrite.
- **`_internal/http.py`**: inlined `HttpTransport` (POST + retry/backoff) + `BearerAuth` (~95 LOC).
- **`build_pipeline` composition**: base retriever → `RewritingRetriever` (outside) →
  `CrossEncoderReranker` (after). Both wrappers are `Retriever`s, so the eval runner measures each
  stage's lift directly.
- New configs: `bm25_rerank.yaml` (jina), `bm25_rerank_local.yaml` (BGE, no key), `semantic.yaml`,
  `hybrid_rerank.yaml`. +26 tests (66 total, ruff clean).

### Notes
- Augmentation is **not** auto-composed by `build_pipeline` (eval measures retrieval; the agent
  seam is for agent consumers). Wrap the returned retriever in an `AugmentationStrategy`.
- The hosted **~0.977** gate needs a `JINA_API_KEY`; the local BGE gate needs `[rerank-local]`.
  In-session verification is mock-based (no key, no model download).

## [0.1.0] - 2026-07-26

### Added
- Core types (`Chunk` / `Document` / `RetrievalResult`) + framework-agnostic Protocols
  (`Retriever`, `Chunker`, `Parser`, `EmbeddingClient`, `ChatClient`, `VectorStore`,
  `Reranker`, `Scorer`).
- `ComponentRegistry` + `@register_*` decorators + `build_pipeline()` (lifted & decoupled
  from koboi/rag/registry.py; zero `koboi.*` imports).
- Ingest: text/html/pdf/docx parsers, paragraph/sentence/fixed chunkers, Mongo-style
  metadata filters, file/HTTP sources with SSRF guard.
- Retrieval: `KeywordRetriever` (TF-IDF cosine) + `BM25Retriever` (BM25Okapi, k1/b),
  with optional synonyms / stopwords (en|id) / Indonesian stemmer (Sastrawi).
- Eval (the wedge): pure-stdlib IR metrics (`recall@_k` / `precision_at_k` / `hit_rate`
  / `mrr` / `ndcg_at_k`), citation precision, seedable bootstrap CI, a `ScorerRegistry`,
  and a `StandaloneEvalRunner` that drives a `Retriever` directly (Mode A — no LLM, no
  API key). Plus A/B stack comparison with paired bootstrap CI and a 9-dimension
  production-readiness rubric (CI-lower-bound gate).
- Golden sets: MS MARCO (EN) corpus builder + bring-your-own JSON loader.
- Workbench CLI: `ragi ingest | eval | compare`.

### Notes
- SemanticChunker deliberately **not** lifted (known-broken upstream); reimplement in v0.4.
- Semantic/Hybrid retrievers, rerank, rewrite, augmentation seam, MCP export, and
  framework adapters are v0.2–v0.5.
