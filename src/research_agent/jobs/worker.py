"""Runs queued jobs through handler functions, and never lets one bad job stop the loop.

What: run_once claims one job, runs its handler, and records success or failure.
run_until_empty repeats that until the queue is empty. Why: the worker is the only
place that decides what happens to a job's outcome, so the rules live in one spot.
The key rule: an exception inside a job is recorded as a failure, never raised out
of the worker. How it fits: JobStore holds the state; handlers do the actual
ingestion work, keyed by job kind.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from research_agent.jobs.store import Job, JobStore
from research_agent.observability.logs import get_logger

log = get_logger(__name__)

Handler = Callable[[dict[str, Any]], dict[str, Any]]
# Returns a reason string to pause the job for human approval, or None to let it run.
ApprovalRule = Callable[[Job], str | None]


def run_once(
    store: JobStore,
    handlers: dict[str, Handler],
    approval_rules: ApprovalRule | None = None,
) -> Job | None:
    """Claim and process one job. Returns its final state, or None if the queue was empty.

    Concept: the worker catches every Exception from the rules and the handler. Each one
    becomes a recorded failure, so a bad document costs one job, not the whole run.
    """
    job = store.claim_next()
    if job is None:
        return None

    try:
        # A job that a person already approved is not asked about again. Without this
        # check, approval would loop: approve, claim, ask, pause, approve...
        if approval_rules is not None and not job.approved:
            reason = approval_rules(job)
            if reason:
                return store.request_approval(job.id, reason)

        handler = handlers.get(job.kind)
        if handler is None:
            # No handler is a permanent problem: retrying cannot add one.
            return store.fail(job.id, f"no handler for job kind {job.kind!r}", permanent=True)

        result = handler(job.payload)
        if not isinstance(result, dict):
            raise TypeError(
                f"handler for {job.kind!r} must return a dict, not {type(result).__name__}"
            )
        return store.complete(job.id, result)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        log.warning("job.failed", job_id=job.id, kind=job.kind, attempt=job.attempts, error=error)
        try:
            return store.fail(job.id, error)
        except Exception as record_exc:  # the store itself failed; report it, do not raise
            log.error("job.record_failed", job_id=job.id, error=str(record_exc))
            return store.get(job.id)


def run_until_empty(
    store: JobStore,
    handlers: dict[str, Handler],
    approval_rules: ApprovalRule | None = None,
    max_jobs: int = 10_000,
) -> list[Job]:
    """Process jobs until none is queued. Returns the jobs touched, in order.

    Retries re-enter the queue, but each job has at most MAX_ATTEMPTS attempts, so the
    loop ends. max_jobs is a safety net on top of that.
    """
    touched: list[Job] = []
    for _ in range(max_jobs):
        job = run_once(store, handlers, approval_rules)
        if job is None:
            break
        touched.append(job)
    return touched
