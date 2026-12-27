"""Structured logging setup for the research agent.

What: configures `structlog`, the library that turns each log call into a record
with named fields. Why: a plain print("retrieved 5 docs") is hard to search later,
but {"event": "retrieved", "docs": 5, "request_id": "..."} can be filtered and
counted. How it fits: every entry point (script, API, MCP server) calls
setup_logging() once at startup, and every other module gets a logger with
get_logger() and tags its work with bind_request_id().
"""

import logging
import sys
import uuid
from typing import TextIO, cast

import structlog

from research_agent.config import settings


def setup_logging() -> None:
    """Call once at process start (script, API, MCP server)."""
    # Concept: log levels. DEBUG < INFO < WARNING < ERROR. The mapping turns the
    # text "INFO" from settings into the numeric level the logger needs. A typo
    # such as LOG_LEVEL=INFOO raises KeyError here, at startup, which is what we
    # want, rather than failing quietly later.
    level = logging.getLevelNamesMapping()[settings.log_level.upper()]

    # Concept: renderer. The renderer is the last step that turns the event dict
    # into the final text. JSON is the machine format. ConsoleRenderer is the
    # human format with colours, used when LOG_JSON=false.
    renderer = (
        structlog.processors.JSONRenderer()
        if settings.log_json
        else structlog.dev.ConsoleRenderer()
    )

    # Concept: processors run in order, each one receiving the event dict from the
    # step before. Order matters. The renderer must be last, because it is the
    # step that turns the dict into a string. Any processor placed after it would
    # receive a string and fail.
    structlog.configure(
        processors=[
            # Pulls in values bound with bind_contextvars (such as request_id), so
            # every line in one request carries the id, even from deep helper code.
            structlog.contextvars.merge_contextvars,
            # Adds a "level" field ("info", "error", ...) so lines can be filtered.
            structlog.processors.add_log_level,
            # Adds a UTC timestamp in ISO 8601 format. UTC means times from machines
            # in different time zones still sort correctly.
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            renderer,
        ],
        # Concept: filtering. Lines below `level` are dropped early, before any
        # processors run, so debug logging costs almost nothing when it is off.
        wrapper_class=structlog.make_filtering_bound_logger(level),
        # Design choice: logs go to stderr, not stdout. A future MCP stdio server
        # uses stdout to send protocol messages to its client. Any log printed
        # there would corrupt the protocol. stderr keeps the two streams apart.
        logger_factory=structlog.PrintLoggerFactory(
            file=cast("TextIO", _LiveStderr())
        ),  # duck-typed file
        # Design choice: by default structlog caches a logger after its first use,
        # so later configure() calls have no effect on it. Turning the cache off
        # means a test (or a second setup_logging() call) can reconfigure logging
        # and see the change right away. The cost is negligible.
        cache_logger_on_first_use=False,
    )


class _LiveStderr:
    """A file-like that writes to whatever `sys.stderr` is at the moment of each write.

    Concept: late binding. `PrintLoggerFactory(file=sys.stderr)` would remember the stream
    object that existed when logging was set up. Test runners and servers swap sys.stderr
    (to capture output) and later close that stream, and every later log line would then fail
    with "I/O operation on closed file". Looking sys.stderr up on each write avoids that.
    """

    def write(self, text: str) -> int:
        return sys.stderr.write(text)

    def flush(self) -> None:
        sys.stderr.flush()


def bind_request_id(request_id: str | None = None) -> str:
    """Attach a request id to all logs in this context (one question = one id)."""
    # Concept: a request id ties together every log line produced while answering
    # one question. When a run goes wrong, you filter by this one id and see the
    # whole story. uuid4().hex[:12] gives a random 12-character id, which is short
    # enough to read and still unique enough for this project.
    rid = request_id or uuid.uuid4().hex[:12]

    # Concept: context variables. A value bound here follows the current request
    # through every function call without being passed as an argument. This works
    # across async tasks too, because each task gets its own copy of the context.
    structlog.contextvars.bind_contextvars(request_id=rid)
    return rid


def get_logger(name: str | None = None):
    """Return a logger. Call it at module level as `log = get_logger(__name__)`."""
    # Concept: a logger is a lightweight object you call like log.info("event",
    # key=value). The name is optional and appears in the output so you can tell
    # which module wrote the line.
    return structlog.get_logger(name)
