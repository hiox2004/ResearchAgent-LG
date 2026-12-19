"""Tests for research_agent.observability.logs.

What this checks: a log line emitted through our logger is written as JSON and
includes the request id bound for the current request, plus any extra fields.
Why it matters: a request id on every line is what lets us follow one question
across the API, graph nodes and model calls. Without it the logs are hard to read.
"""

import json

import structlog

from research_agent.config import settings
from research_agent.observability.logs import bind_request_id, get_logger, setup_logging


def test_json_log_carries_request_id(capsys, monkeypatch):
    # Arrange
    # monkeypatch temporarily changes a setting and restores it after the test,
    # so tests don't leak state into each other (e.g. a later test that expects
    # human-readable logs would otherwise get JSON).
    monkeypatch.setattr(settings, "log_json", True)
    monkeypatch.setattr(settings, "log_level", "INFO")
    # structlog keeps context variables (like request_id) in global state.
    # Clearing them first makes sure a leftover id from another test can't sneak in.
    structlog.contextvars.clear_contextvars()

    # Act
    setup_logging()  # configure structlog once, the way a real program does at startup
    rid = bind_request_id()  # attach a fresh request id to this "request" context
    get_logger().info("hello", answer=42)

    # Assert
    # capsys is a pytest fixture that captures what the code prints to stdout/stderr
    # so we can assert on it. Our logs go to stderr (see setup_logging), so we read .err.
    # We take the last line because earlier output (if any) comes before our log call.
    line = capsys.readouterr().err.strip().splitlines()[-1]
    record = json.loads(line)  # a JSON log line is just a dict once parsed
    assert record["event"] == "hello"
    assert record["request_id"] == rid
    assert record["answer"] == 42
