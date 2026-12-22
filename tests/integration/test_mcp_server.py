"""End-to-end MCP stdio round-trip: a real ``mcp`` client -> ragi ``search`` tool.

Spawns the server as a subprocess (BM25 over a temp corpus) and drives it with the official
``mcp`` client SDK: initialize -> tools/list -> tools/call. This is a genuine client->server
MCP round-trip, so it is protocol-compatible with Claude Desktop / Cursor by construction.
Skipped when the ``[mcp]`` extra is absent.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "src"

# Subprocess server: build a BM25 pipeline over argv[1] corpus dir, then serve stdio.
_SERVER_SCRIPT = (
    "import sys, ragi; ragi.register_builtins(); "
    "r = ragi.build_pipeline({'enabled':True,'chunker':'paragraph','retriever':'bm25',"
    "'documents':[{'path':sys.argv[1]}]}); "
    "from ragi.export.mcp import RagWorkbenchMCPServer; "
    "RagWorkbenchMCPServer(r).run_stdio()"
)


# Same pipeline through the shipped entry point: ``ragi serve <config>``.
_CLI_SCRIPT = "import sys; from ragi.workbench.cli import main; sys.exit(main(['serve', sys.argv[1]]))"


@pytest.mark.parametrize("entry", ["server_class", "cli_serve"])
async def test_mcp_stdio_search_round_trip(tmp_path, entry):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("the mitochondrion is the powerhouse of the cell")
    (corpus / "b.txt").write_text("photosynthesis converts sunlight into chemical energy in plants")
    if entry == "server_class":
        args = ["-c", _SERVER_SCRIPT, str(corpus)]
    else:
        config = tmp_path / "config.yaml"
        config.write_text(
            f"enabled: true\nchunker: paragraph\nretriever: bm25\ndocuments:\n  - path: {json.dumps(str(corpus))}\n"
        )
        args = ["-c", _CLI_SCRIPT, str(config)]
    params = StdioServerParameters(
        command=sys.executable,
        args=args,
        env={"PYTHONPATH": str(SRC), "PATH": os.environ.get("PATH", "")},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert "search" in [t.name for t in tools.tools]

            result = await session.call_tool("search", {"query": "photosynthesis sunlight energy", "top_k": 2})
            text = "".join(getattr(c, "text", "") for c in result.content)
            assert "photosynthesis" in text.lower()
            assert "Source: b" in text  # gold doc cited in the markdown
            assert result.isError is not True
