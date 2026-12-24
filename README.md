# ragi

[![CI](https://github.com/hedypamungkas/ragi/actions/workflows/ci.yml/badge.svg)](https://github.com/hedypamungkas/ragi/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

> ***Retrieval that rises.*** — named for the **sourdough starter** (*ragi*, Indonesian): a
> living culture you **cultivate**, **measure before you bake**, and **share**. Tend your RAG the
> same way — feed it data, measure it honestly, then ship the tuned stack to any agent.

**Eval-first, agent-agnostic RAG toolkit.** Define a retrieval stack, measure it on a
real IR golden set (offline, reproducible), iterate with statistical confidence, then
ship the tuned stack as a **portable retrieval contract** — a Python library, an MCP
server, or a tool-schema — that any agent can consume (koboi, LangChain, LlamaIndex,
OpenAI / Claude SDK, v0, …).

> *define → measure → iterate → ship*

## Why

RAG frameworks such as LlamaIndex and Haystack ship evaluation components too. ragi is a small
toolkit built around that step: the same config you measure is the one you compare, gate in CI and
serve, and the tuned stack is portable to other agent frameworks. A **lexical-only baseline runs the
retrieval loop with zero API key** — measure your retrieval quality for free *before* paying for
embeddings.

Reproducible baselines on a real MS MARCO golden set (built locally via one script;
HF-cached, license-light): BM25 recall@10 ≈ **0.82–0.90** lexical, climbing to **~0.98**
with a jina cross-encoder rerank (that step needs a `JINA_API_KEY`). Numbers you reproduce
yourself with `ragi eval` — measured, not vibes.

## Install

```bash
pip install ragi-toolkit                  # core, from PyPI  ->  import ragi
pip install "ragi-toolkit[mcp,parsers]"   # + MCP server + text/html/pdf/docx parsers
```

From source (contributors):

```bash
pip install -e ".[dev,parsers]"           # editable + tests + linters
```

## Quickstart (closed loop, no API key)

After `pip install ragi-toolkit`, in an empty directory:

<!-- quickstart: executed by tests/integration/test_readme.py -->
```bash
# 1. define two stacks
cat > keyword.yaml <<'YAML'
chunker: paragraph
retriever: keyword
documents:
  - path: my_docs
YAML
cat > bm25.yaml <<'YAML'
chunker: paragraph
retriever: bm25
documents:
  - path: my_docs
YAML

# 2. smoke-test on the built-in 5-query corpus
ragi eval bm25.yaml

# 3. add your own documents and golden queries
mkdir -p my_docs
echo "Refunds are accepted within 30 days of purchase." > my_docs/refunds.txt
echo "Standard shipping takes five business days." > my_docs/shipping.txt
cat > golden.json <<'JSON'
{"name": "my-docs", "corpus_dir": "my_docs", "qrels": [
  {"query": "how long do refunds take to expire", "gold_needles": ["within 30 days"]},
  {"query": "when will my shipping arrive", "gold_needles": ["five business days"]}
]}
JSON

# 4. measure, then A/B compare with a paired bootstrap CI on the difference
ragi eval bm25.yaml --dataset byo --qrels golden.json
ragi compare keyword.yaml bm25.yaml --dataset byo --qrels golden.json --metric recall@10
```

A gold needle is a short snippet that a relevant chunk must contain. The rubric needs at least 120
queries before it can pass. The corpus is `--corpus DIR` if given, else the dataset's `corpus_dir`,
else the config's `documents`.

As a library, with the same `my_docs`:

```python
import asyncio
import ragi

ragi.register_builtins()
retriever = ragi.build_pipeline({
    "chunker": "paragraph",
    "retriever": "bm25",
    "documents": [{"path": "my_docs"}],
})
results = asyncio.run(retriever.retrieve("how do refunds work", top_k=5))
print(results[0].chunk.content)
```

### Draft a golden set from your documents

```bash
OPENAI_API_KEY=... ragi make-qrels bm25.yaml --out drafts.json -n 20   # at most 40 model calls
ragi review-qrels drafts.json                                          # accept, edit or reject each one
ragi eval bm25.yaml --dataset byo --qrels drafts.json
```

This sends the sampled passages to the model you configure. Each draft needs an exact quote from its
passage, is marked `provenance: llm`, and **counts as gold only after a person accepts it**. Drafted
questions tend to reuse the passage's words, which favours keyword search. Add real user questions
before you compare lexical with semantic stacks.

### Catch regressions in CI

```bash
ragi eval bm25.yaml --dataset byo --qrels golden.json --output baseline.json     # commit this file
ragi eval bm25.yaml --dataset byo --qrels golden.json --baseline baseline.json   # exit 1 on a regression
```

A metric regresses when the whole 95% confidence interval of its paired change is below zero. Small
sets rarely reach that, so add `--max-drop 0.05` to also fail on any larger drop in the mean. The
record holds the resolved config without secrets or file locations, corpus and dataset hashes,
versions, and scores per hashed query. If the dataset, corpus or settings change, record a new
baseline.

### Embeddings and strict evals

Semantic, hybrid and vectorstore stacks need an `embedder:` section. `query_rewrite` and `hyde` need
a `chat:` section with the same keys:

```yaml
retriever: hybrid
embedder:
  provider: openai               # any OpenAI-compatible endpoint
  model: text-embedding-3-small
  # base_url: https://gateway.example/v1
  # api_key_env: MY_GATEWAY_KEY  # variable that holds the key; default OPENAI_API_KEY
```

If `chat:` names no model, ragi uses `gpt-6-luna` with `reasoning_effort: none`. Name a model that your
gateway has if you set `base_url`. By default ragi sends `temperature: 0`, which some reasoning models
reject; `temperature: null` leaves it out:

```yaml
chat:
  model: my-reasoning-model
  temperature: null
  reasoning_effort: low
```

**Only run config files you trust.** `custom_modules:` imports Python code, and `base_url` with
`api_key_env` decides which environment variable is sent as the key, and to which server.

`ragi eval`, `compare` and `ingest` fail if part of the stack cannot run: a missing key, an
unreachable provider, or a misspelt name or option. Otherwise you would get a score for a different
stack. Pass `--allow-fallback` to continue with a warning. `ragi serve` and the library stay
fail-soft; use `with ragi.strict():` to opt in.

### Reproduce the MS MARCO baseline

This needs a source checkout, because the golden set is built locally:

```bash
pip install -e ".[eval]"
python scripts/build_ir_corpus.py      # downloads once, then HF-cached
ragi eval configs/bm25_baseline.yaml --dataset msmarco -n 120
ragi compare configs/bm25_baseline.yaml configs/bm25_stopwords.yaml --dataset msmarco --metric recall@10
```

## Status

**v1.0 — productionized (CI-gated).** The feature arc (v0.1–v0.5) is complete; v1.0 adds the
trust layer. See [CONTRIBUTING.md](CONTRIBUTING.md) (local gates) +
[docs/architecture.md](docs/architecture.md) (design). Phased roadmap:

| Slice | Ships |
|---|---|
| **v0.1** ✅ | lexical retrieval (keyword/BM25) + retrieval-only eval (recall@k / MRR / nDCG / precision + bootstrap CI) + A/B compare + 9-dim rubric |
| **v0.2** ✅ | semantic/hybrid + cross-encoder rerank (jina/cohere/local) + query-rewrite/HyDE + augmentation seam — all as composable Retriever wrappers |
| **v0.3** ✅ | MCP server export (read-only) + tool-schema (MCP/OpenAI/Anthropic) + LangChain/LlamaIndex adapters |
| **v0.4** ✅ | Mode B end-to-end eval (faithfulness NLI) + full 9-dim rubric + TyDi-id native baseline |
| **v0.5** ✅ | VectorStore (memory/faiss/chroma/pgvector) + SemanticChunker + s3/firecrawl + OpenAI/Claude SDK adapters — **feature-complete** |

## Ship to any agent (v0.3)

A tuned stack becomes a portable retrieval contract three ways:

**1. MCP server** (Claude Desktop / Cursor / any MCP client) — one read-only `search` tool:

```bash
pip install "ragi-toolkit[mcp]"
ragi serve configs/bm25_baseline.yaml --transport stdio
```

Claude Desktop `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "ragi": {
      "command": "ragi",
      "args": ["serve", "/abs/path/to/configs/bm25_baseline.yaml", "--transport", "stdio"]
    }
  }
}
```

**2. Tool-schema** (OpenAI function-calling / Claude `tool_use`):

```bash
ragi export-tool-schema --format openai      # or: mcp | anthropic | base
```

**3. Framework adapters** (LangChain / LlamaIndex):

```python
# pip install "ragi-toolkit[adapters-langchain]"
from ragi.adapters.langchain import LangChainRetrieverAdapter
lc = LangChainRetrieverAdapter(ragi_retriever=retriever, top_k=5)
docs = lc.invoke("your query")   # -> list[langchain_core.documents.Document]
```

## Measure answer quality (v0.4 — Mode B)

Mode A measures **retrieval**; Mode B measures the **answer** — is it faithful (grounded, not
hallucinated), correct, and does it abstain on out-of-scope queries?

```bash
# needs OPENAI_API_KEY (Mode B generates + judges answers via a chat model)
OPENAI_API_KEY=... ragi eval configs/bm25_rerank.yaml --dataset msmarco --mode end_to_end -n 120
```

The chat model is `gpt-6-luna`; choose another with `--chat-model`. For a model that rejects
`temperature`, add `--chat-temperature omit`, and set `--chat-reasoning-effort` if it needs one.

Faithfulness uses **NLI claim-decomposition** (decompose the answer into atomic claims, NLI-check
each vs the retrieved context → coverage ratio) — not RAGAS, which stalls on OpenAI-compatible
gateways. Production targets: faithfulness ≥ 0.8, answer-correctness ≥ 0.75. The full **9-dimension
rubric** weights faithfulness highest (0.18) > ranking (0.17) > correctness (0.13) > …

**TyDi-id native Indonesian baseline** (`--dataset tydi-id`, Mode A needs no key): natively-collected
(not machine-translated) — BM25 recall@10 ≈ 0.97. Closes the translation-inflation caveat; the
SEA-aware differentiator.

## Scale + completeness (v0.5 — feature-complete)

**VectorStore backends** — the scale path for >100k-chunk corpora (`SemanticRetriever` stays the
in-memory-cosine path for smaller ones):

```python
ragi.build_pipeline({
    "retriever": "vectorstore",
    "vectorstore": {"backend": "faiss"},   # or chroma / pgvector / memory
    "documents": [{"path": "data/corpus"}],
    "embedder": {"model": "text-embedding-3-small"},   # or pass embedder=...
})
```

`memory` is always available; `faiss` (`[vector-faiss]`), `chroma` (`[vectorstore-chroma]`), and
`pgvector` (`[vectorstore-pgvector]`) are import-gated. **SemanticChunker** (embedding-aware greedy
merge), **s3/firecrawl** sources (`[rag-cloud]`), and **OpenAI/Claude SDK tool-call adapters**
(`adapters/openai.py` + `adapters/anthropic.py` — for non-MCP SDK agents) round out the stack.

v0.5 is the **capstone** — all 5 roadmap slices shipped. **v1.0** then added the trust layer:
CI gates (ruff / format / coverage / bandit / pip-audit), packaging, and dev docs. See
[CHANGELOG.md](CHANGELOG.md).

**v2.0** makes evals fail instead of measuring a stack that did not run, makes all vector stores behave the
same, and adds `sync` to keep a saved index up to date. Some defaults, scores and document IDs changed:
read the [changelog](CHANGELOG.md) before upgrading from 1.x.

## Design

- **Framework-agnostic by Protocol, not inheritance** — adapt any framework's objects.
- **Eval-first** — a `StandaloneEvalRunner` drives the retriever directly (isolating
  retrieval quality from LLM variance), not an agent loop.
- **Fail-soft serving, strict measurement** — when serving, unknown components warn-and-fallback and
  rerank outages return base results; when measuring, either one fails the run.

## License

Apache-2.0.
