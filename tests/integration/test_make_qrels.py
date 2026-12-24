"""Draft -> review -> eval with a mock model; unreviewed drafts must never count as gold."""

from __future__ import annotations

import json

import pytest

from ragi.chat.openai import OpenAIChatClient
from ragi.errors import EvalError, LLMServerError
from ragi.eval.datasets import is_reviewed, load_dataset_csv, load_dataset_json
from ragi.eval.make_qrels import draft_qrels, review_qrels
from ragi.types import Chunk
from ragi.workbench.cli import main


def _reply(**kw):
    draft = {"question": "When can I return it?", "answer": "30 days", "evidence": "within 30 days", **kw}
    return json.dumps(draft)


class _Chat:
    model = "mock-model"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    async def complete(self, messages):
        self.prompts.append(messages[0]["content"])
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


CHUNKS = [Chunk(f"c{i}", f"d{i}", f"Item {i}: refunds are accepted within 30 days.") for i in range(6)]


async def test_drafts_are_pending_with_provenance():
    drafts, discarded = await draft_qrels(CHUNKS, _Chat(f"```json\n{_reply()}\n```"), n=2)
    assert discarded == 0 and len(drafts) == 2
    assert drafts[0]["review"] == "pending"
    assert drafts[0]["provenance"] == {"source": "llm", "model": "mock-model"}
    assert drafts[0]["gold_needles"] == ["within 30 days"]
    assert drafts[0]["gold_doc"] in {c.doc_id for c in CHUNKS}


@pytest.mark.parametrize(
    "bad",
    ["not json", "[]", _reply(evidence="within 90 days"), _reply(evidence="30 days"), _reply(question="")],
)
async def test_unusable_replies_are_discarded_and_calls_are_bounded(bad):
    chat = _Chat(bad)
    assert await draft_qrels(CHUNKS, chat, n=2) == ([], 4)
    assert len(chat.prompts) == 4  # 2n


async def test_provider_error_keeps_earlier_drafts():
    drafts, _ = await draft_qrels(CHUNKS, _Chat(_reply(), LLMServerError("503")), n=3)
    assert len(drafts) == 1
    with pytest.raises(LLMServerError):
        await draft_qrels(CHUNKS, _Chat(LLMServerError("503")), n=3)


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        ({}, True),  # hand-written
        ({"review": "accepted", "provenance": {"source": "llm"}}, True),
        ({"review": "pending"}, False),
        ({"review": "rejected"}, False),
        ({"review": "Accepted?"}, False),  # anything unexpected fails closed
        ({"provenance": {"source": "llm"}}, False),  # the review field was deleted
    ],
)
def test_is_reviewed(item, expected):
    assert is_reviewed(item) is expected


def _write(path, reviews):
    qrels = [
        {
            "query": f"q{i}",
            "gold_needles": ["within 30 days"],
            "review": review,
            "provenance": {"source": "llm"},
            "passage": "p\x1b[2J",
        }
        for i, review in enumerate(reviews)
    ]
    path.write_text(json.dumps({"qrels": qrels}), encoding="utf-8")
    return path


def test_loaders_skip_everything_a_person_did_not_accept(tmp_path):
    path = _write(tmp_path / "q.json", ["accepted", "pending", "rejected"])
    assert [q.query for q in load_dataset_json(path).qrels] == ["q0"]
    with pytest.raises(EvalError, match="ragi review-qrels"):
        load_dataset_json(_write(path, ["pending"]))
    csv = tmp_path / "q.csv"
    csv.write_text("query,gold_needles,review\nq0,n,accepted\nq1,n,pending\nq2,n,\n", encoding="utf-8")
    assert [q.query for q in load_dataset_csv(csv).qrels] == ["q0", "q2"]


def test_review_decisions_are_saved_as_they_are_made(tmp_path):
    path = _write(tmp_path / "q.json", ["pending"] * 5)
    answers = iter(["a", "?", "r", "e", "", "e", "better question", "s", "q"])
    shown: list[str] = []
    counts = review_qrels(path, ask=lambda _: next(answers), show=shown.append)
    assert counts == {"accepted": 2, "rejected": 1, "pending": 2}
    qrels = json.loads(path.read_text())["qrels"]
    assert [q["review"] for q in qrels] == ["accepted", "rejected", "accepted", "pending", "pending"]
    assert qrels[2]["query"] == "better question" and qrels[2]["provenance"]["edited"] is True
    assert "passage" not in qrels[0] and "passage" in qrels[3]
    assert "\x1b" not in "".join(shown)  # no terminal escapes from document text


def test_end_of_input_stops_the_review(tmp_path):
    def eof(_):
        raise EOFError

    path = _write(tmp_path / "q.json", ["pending"])
    assert review_qrels(path, ask=eof, show=lambda _: None)["pending"] == 1


def test_cli_draft_review_eval(tmp_path, monkeypatch, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "refunds.txt").write_text("Returns are accepted within 30 days.", encoding="utf-8")
    config = tmp_path / "c.yaml"
    config.write_text(
        f"retriever: semantic\ndocuments:\n  - path: {tmp_path / 'docs'}\nchat: {{model: m}}\n", encoding="utf-8"
    )
    out = tmp_path / "golden.json"
    make = ["make-qrels", str(config), "--out", str(out), "-n", "1"]

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(make) == 1 and not out.exists()
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err

    async def complete(self, messages):  # noqa: ARG001
        return _reply(question="When are returns accepted?")

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(OpenAIChatClient, "complete", complete)
    assert main(make) == 0
    with pytest.raises(SystemExit, match="exists"):  # never overwrite reviewed work
        main(make)

    lexical = tmp_path / "bm25.yaml"
    lexical.write_text(f"retriever: bm25\ndocuments:\n  - path: {tmp_path / 'docs'}\n", encoding="utf-8")
    evaluate = ["eval", str(lexical), "--dataset", "byo", "--qrels", str(out)]
    assert main(evaluate) == 1  # drafts alone are not a golden set
    assert "no reviewed queries" in capsys.readouterr().err

    monkeypatch.setattr("builtins.input", lambda _: "a")
    assert main(["review-qrels", str(out)]) == 0
    assert main(evaluate) == 0
    assert "n=1" in capsys.readouterr().out
