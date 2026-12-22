"""Unit tests for the OpenAI / Anthropic SDK tool-call adapters (pure stdlib, no SDK)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ragi.adapters.anthropic import execute_anthropic_tool_call
from ragi.adapters.openai import execute_openai_tool_call
from ragi.retrieval.retriever import KeywordRetriever
from ragi.types import Chunk

CHUNKS = [Chunk("c1", "d1", "the mitochondrion is the powerhouse of the cell", metadata={"source": "bio"})]
RETRIEVER = KeywordRetriever(chunks=CHUNKS)


class _OpenAIToolCall(SimpleNamespace):
    """Mimic the openai SDK ToolCall shape (function.arguments is a JSON string)."""


def test_openai_adapter_parses_json_arguments():
    tc = _OpenAIToolCall(
        id="1",
        function=SimpleNamespace(name="search", arguments='{"query": "mitochondrion powerhouse", "top_k": 2}'),
    )
    out = execute_openai_tool_call(RETRIEVER, tc)
    assert "Source: bio" in out
    assert "mitochondrion" in out.lower()


def test_openai_adapter_accepts_dict_shape():
    tc = {"function": {"name": "search", "arguments": '{"query": "mitochondrion"}'}}
    out = execute_openai_tool_call(RETRIEVER, tc)
    assert isinstance(out, str) and out


def test_anthropic_adapter_parses_input_dict():
    tool_use = SimpleNamespace(name="search", input={"query": "mitochondrion powerhouse", "top_k": 2})
    out = execute_anthropic_tool_call(RETRIEVER, tool_use)
    assert "Source: bio" in out


def test_anthropic_adapter_accepts_dict_shape():
    tool_use = {"name": "search", "input": {"query": "mitochondrion"}}
    out = execute_anthropic_tool_call(RETRIEVER, tool_use)
    assert isinstance(out, str) and out


@pytest.mark.parametrize(("asked", "returned"), [(-1, 1), (0, 1), (3, 3), (10**9, 50)])
def test_adapters_clamp_top_k(asked, returned):
    retriever = KeywordRetriever(chunks=[Chunk(f"c{i}", f"d{i}", "widgets and gears") for i in range(60)])
    args = {"query": "widgets", "top_k": asked}
    outputs = [
        execute_openai_tool_call(retriever, {"function": {"name": "search", "arguments": json.dumps(args)}}),
        execute_anthropic_tool_call(retriever, {"name": "search", "input": args}),
    ]
    assert [out.count("[Source: ") for out in outputs] == [returned, returned]
