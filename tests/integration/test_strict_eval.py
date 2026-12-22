"""CLI evals measure the configured stack or fail; serving the same config stays fail-soft."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml

import ragi
from ragi._internal.http import HttpTransport
from ragi.embeddings.cache import clear_embedding_cache
from ragi.embeddings.mock import MockEmbeddingClient
from ragi.embeddings.openai import OpenAIEmbeddingClient, build_embedder
from ragi.errors import ConfigError, LLMServerError
from ragi.workbench.cli import main

EMBEDDER = {"model": "m"}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    clear_embedding_cache()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    yield
    clear_embedding_cache()


@pytest.fixture
def provider(monkeypatch):
    """Fake OpenAI-compatible provider at the transport seam; records request paths."""
    calls: list[str] = []

    async def post(self, path, body):  # noqa: ARG001
        calls.append(path)
        if path == "/chat/completions":
            return {"choices": [{"message": {"content": "mitochondrion ATP"}}]}
        texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
        return {"data": [{"embedding": v} for v in await MockEmbeddingClient().embed_batch(texts)]}

    monkeypatch.setattr(HttpTransport, "post", post)
    return calls


@pytest.fixture
def config(tmp_path):
    def write(**conf):
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump(conf), encoding="utf-8")
        return str(path)

    return write


@pytest.mark.parametrize(
    "stack",
    [
        {"retriever": "semantic"},
        {"retriever": "hybrid"},
        {"retriever": "vectorstore", "vectorstore": {"backend": "memory"}},
        {"retriever": "bm25", "chunker": "semantic", "semantic_threshold": 0.9},
    ],
)
def test_embedding_stacks_run_from_config(stack, config, provider, capsys):
    assert main(["eval", config(**stack, embedder=EMBEDDER)]) == 0
    assert "/embeddings" in provider
    recall = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("retrieval_recall"))
    assert float(recall.split()[1]) > 0


def test_rewrite_uses_the_chat_section(config, provider):
    assert main(["eval", config(retriever="bm25", hyde=True, chat={"model": "m"})]) == 0
    assert "/chat/completions" in provider


BAD_STACKS = {
    "no embedder section": ({"retriever": "semantic"}, "needs an embedder"),
    "hybrid without embedder": ({"retriever": "hybrid"}, "needs an embedder"),
    "vectorstore without embedder": ({"retriever": "vectorstore"}, "needs an embedder"),
    "misspelt retriever": ({"retriever": "bm52"}, "Unknown retriever 'bm52'"),
    "misspelt chunker": ({"chunker": "paragraf"}, "Unknown chunker 'paragraf'"),
    "misspelt option": ({"retriever": "bm25", "stopword": True}, "Did you mean 'stopwords'?"),
    "misspelt nested option": ({"rerank": {"provider": "local", "modle": "x"}}, "Did you mean 'model'?"),
    "section is not a mapping": ({"rerank": "jina"}, "'rerank' must be a mapping"),
    "rerank without key": ({"rerank": {"provider": "jina"}}, "no api_key"),
    "rewrite without chat": ({"query_rewrite": True}, "no chat client"),
    "missing custom module": ({"custom_modules": ["no.such.module"]}, "Failed to import"),
}


@pytest.mark.parametrize(("stack", "message"), BAD_STACKS.values(), ids=BAD_STACKS)
def test_eval_and_compare_refuse_to_measure_a_fallback(stack, message, config, capsys):
    path = config(**stack)
    for argv in (["eval", path], ["compare", path, path]):
        assert main(argv) == 1
        captured = capsys.readouterr()
        assert message in captured.err
        assert "mean" not in captured.out  # no number is reported


def test_unset_api_key_names_the_variable_and_never_a_value(config, monkeypatch, capsys):
    monkeypatch.delenv("GATEWAY_KEY", raising=False)
    path = config(retriever="semantic", embedder={**EMBEDDER, "api_key_env": "GATEWAY_KEY"})
    assert main(["eval", path]) == 1
    assert "GATEWAY_KEY is not set" in capsys.readouterr().err
    path = config(retriever="semantic", embedder={**EMBEDDER, "api_key": "sensitive"})
    assert main(["eval", path]) == 1  # keys do not belong in the config file
    err = capsys.readouterr().err
    assert "api_key" in err and "sensitive" not in err


@pytest.mark.parametrize("retriever", ["semantic", "hybrid", "vectorstore"])
def test_provider_outage_fails_the_eval(retriever, config, monkeypatch, capsys):
    async def down(self, path, body):  # noqa: ARG001
        raise LLMServerError("503")

    monkeypatch.setattr(HttpTransport, "post", down)
    path = config(retriever=retriever, embedder=EMBEDDER)
    assert main(["eval", path]) == 1
    assert "did not run" in capsys.readouterr().err
    assert main(["eval", path, "--allow-fallback"]) == 0


def test_library_and_serve_path_stay_fail_soft(tmp_path):
    (tmp_path / "a.txt").write_text("alpha beta", encoding="utf-8")
    ragi.register_builtins()
    conf = {"retriever": "semantic", "stopword": True, "documents": [{"path": str(tmp_path)}]}
    results = asyncio.run(ragi.build_pipeline(conf).retrieve("alpha"))
    assert [r.retrieval_method for r in results] == ["semantic (fallback to keyword)"]
    with ragi.strict(), pytest.raises(ragi.FallbackError):
        ragi.build_pipeline(conf)


def test_lexical_stack_ignores_an_unused_embedder_section(config, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert main(["eval", config(retriever="bm25", embedder=EMBEDDER)]) == 0


def test_unknown_provider_is_a_config_error():
    with pytest.raises(ConfigError, match="Unknown embedder provider"):
        build_embedder({"provider": "opnai"})


def test_client_survives_a_new_event_loop():
    """The semantic chunker and the eval each use their own ``asyncio.run``."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive: the pooled connection outlives the first loop

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"data": [{"embedding": [1.0]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = OpenAIEmbeddingClient("k", base_url=f"http://127.0.0.1:{server.server_port}")
        assert [asyncio.run(client.embed("x")) for _ in range(3)] == [[1.0]] * 3
    finally:
        server.shutdown()
        server.server_close()
