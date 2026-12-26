"""Job handlers: the functions the worker runs for each job kind, and the registry that maps
kinds to them.

What: `live_cycle_handler(payload)` runs one live cycle (fetch new papers, index them) from a job
payload and returns a plain dict of counts. `default_handlers()` builds the registry the worker
takes: a dict from job kind to handler. Why: the scheduled live update should go through the same
durable queue as the other ingestion work, so a failed run is recorded and can be retried. How it
fits: jobs/worker.py's run_once and run_until_empty take this dict as their `handlers` argument;
the cycle itself lives in live/cycle.py. The cycle function and the data folder are parameters,
so the tests drive the handler with a fake cycle and never touch arXiv.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from research_agent.config import settings
from research_agent.jobs.worker import Handler
from research_agent.live.cycle import CycleReport, run_cycle

# Concept: the job kind is the key the worker uses to find a handler. A job submitted with this
# kind runs live_cycle_handler; a kind with no entry is recorded as a permanent failure.
LIVE_CYCLE_KIND = "live_cycle"

DEFAULT_CATEGORIES = ["cs.CL", "cs.IR", "cs.LG"]
DEFAULT_DAYS = 7
DEFAULT_MAX_RESULTS = 25

# Concept: the cycle function's type. A fake with the same keyword arguments fits, which is how
# the tests stand in for run_cycle.
CycleRunner = Callable[..., CycleReport]


def _categories(payload: dict[str, Any]) -> list[str]:
    raw = payload.get("categories", DEFAULT_CATEGORIES)
    # Concept: the payload comes from a queue row, so it is checked before use. A bare string
    # would otherwise be split into single characters by the query builder.
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError("payload 'categories' must be a list of arXiv category strings")
    return raw


def _int(payload: dict[str, Any], name: str, default: int) -> int:
    value = payload.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"payload {name!r} must be a whole number of at least 1")
    return value


def live_cycle_handler(
    payload: dict[str, Any],
    *,
    cycle: CycleRunner = run_cycle,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one live cycle for this job and return its counts as a plain dict.

    Concept: the handler returns a dict because the worker stores it as the job's result, as
    JSON. Everything in it is a number, a string or a list of strings.
    """
    report = cycle(
        data_dir if data_dir is not None else settings.data_dir,
        categories=_categories(payload),
        days=_int(payload, "days", DEFAULT_DAYS),
        max_results=_int(payload, "max_results", DEFAULT_MAX_RESULTS),
    )
    return {
        "added": report.added,
        "skipped": report.skipped,
        "failed": list(report.failed),
        "index_ran": report.index_ran,
        "chunks_embedded": report.chunks_embedded,
        "index_summary": report.index_summary,
        "stamp": report.stamp,
        "summary": report.summary(),
    }


def default_handlers(
    cycle: CycleRunner = run_cycle,
    data_dir: Path | None = None,
) -> dict[str, Handler]:
    """The registry the worker takes. Pass it as `handlers` to run_once or run_until_empty.

    Concept: the registry is built by a function, not a module-level dict, so a test or a
    different deployment can supply its own cycle and data folder. `partial` binds those two
    arguments and leaves a plain one-argument handler, which is what the worker calls.
    """
    return {
        LIVE_CYCLE_KIND: partial(live_cycle_handler, cycle=cycle, data_dir=data_dir),
    }
