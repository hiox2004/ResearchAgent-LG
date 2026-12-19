"""Tests for the JSONL tracer. No network, writes only into pytest's tmp_path.

What: checks that each emit appends exactly one parseable line with the fixed keys first,
that a None path does nothing, and that a field named like a reserved key is refused.
Why: the trace is the only record of what the loop did, so a malformed or misattributed
line would make a bad run look fine. How it fits: graph/nodes.py relies on `emit`.
"""

import json
from pathlib import Path

import pytest

from research_agent.graph.tracing import Tracer


def test_emit_appends_one_json_line_per_call(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "trace.jsonl"  # parent folder does not exist yet
    tracer = Tracer(path)

    tracer.emit("req-1", "retrieve", n_retrieved=5)
    tracer.emit("req-1", "grade", n_kept=2)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["request_id"] == "req-1"
    assert first["node"] == "retrieve"
    assert first["n_retrieved"] == 5
    assert "ts" in first
    # The fixed keys come first, so every line starts the same way.
    assert list(first)[:3] == ["ts", "request_id", "node"]


def test_none_path_is_a_no_op(tmp_path: Path) -> None:
    tracer = Tracer(None)

    tracer.emit("req-1", "retrieve", n_retrieved=5)

    # Nothing was written anywhere under the working folder for this test.
    assert list(tmp_path.iterdir()) == []


def test_non_json_values_are_written_as_text(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    Tracer(path).emit("req-1", "retrieve", where=tmp_path)

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["where"] == str(tmp_path)


def test_field_named_like_a_reserved_key_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(path)

    # A field called "ts" would overwrite the timestamp and misdate the line. (request_id and
    # node cannot be passed as keywords at all: they are positional parameters of emit.)
    with pytest.raises(ValueError, match="reserved"):
        tracer.emit("req-1", "grade", ts="yesterday")
    assert not path.exists()
