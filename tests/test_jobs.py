"""Tests for research_agent.jobs (store and worker).

What this checks: the ingestion queue's guarantees. Submitting the same work twice
creates one job. Claims are atomic and oldest-first. A failing job is retried, then
stays failed with every error recorded. A job needing approval is not claimed until a
person approves it. The worker never raises out of a job. Why it matters: ingestion
runs unattended, so these rules are what stop duplicate, lost or silently broken work.
Everything runs offline in a temporary folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from research_agent.jobs.store import MAX_ATTEMPTS, InvalidTransition, JobStore, idempotency_key
from research_agent.jobs.worker import run_once, run_until_empty


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "jobs.sqlite3")


def test_submit_is_idempotent_for_identical_work(store: JobStore):
    first = store.submit("ingest", {"arxiv_id": "2210.03629", "version": 1})
    again = store.submit("ingest", {"version": 1, "arxiv_id": "2210.03629"})  # key order differs

    assert again.id == first.id
    assert len(store.list_jobs()) == 1


def test_different_payload_or_kind_is_a_different_job(store: JobStore):
    a = store.submit("ingest", {"arxiv_id": "1"})
    b = store.submit("ingest", {"arxiv_id": "2"})
    c = store.submit("index", {"arxiv_id": "1"})

    assert len({a.id, b.id, c.id}) == 3


def test_idempotency_key_is_canonical_sha256():
    assert idempotency_key("k", {"b": 1, "a": 2}) == idempotency_key("k", {"a": 2, "b": 1})
    assert len(idempotency_key("k", {})) == 64


def test_submitting_a_finished_job_returns_it_without_requeueing(store: JobStore):
    job = store.submit("ingest", {"id": 1})
    store.claim_next()
    store.complete(job.id, {"ok": True})

    again = store.submit("ingest", {"id": 1})

    assert again.state == "succeeded"
    assert store.claim_next() is None


def test_claim_is_oldest_first_and_marks_running(store: JobStore):
    first = store.submit("ingest", {"n": 1})
    second = store.submit("ingest", {"n": 2})

    claimed = store.claim_next()

    assert claimed is not None
    assert claimed.id == first.id
    assert claimed.state == "running"
    assert claimed.attempts == 1
    assert store.claim_next().id == second.id  # type: ignore[union-attr]
    assert store.claim_next() is None


def test_a_job_is_never_claimed_twice_across_connections(tmp_path: Path):
    path = tmp_path / "jobs.sqlite3"
    JobStore(path).submit("ingest", {"n": 1})

    # Two separate store objects stand in for two worker processes.
    got = [JobStore(path).claim_next(), JobStore(path).claim_next()]

    assert sum(job is not None for job in got) == 1


def test_complete_stores_result_and_rejects_a_second_outcome(store: JobStore):
    job = store.submit("ingest", {"n": 1})
    store.claim_next()

    done = store.complete(job.id, {"chunks": 12})

    assert done.state == "succeeded"
    assert done.result == {"chunks": 12}
    with pytest.raises(InvalidTransition):
        store.complete(job.id, {"chunks": 13})


def test_failure_is_retried_then_becomes_permanent(store: JobStore):
    job = store.submit("ingest", {"n": 1})

    for attempt in range(1, MAX_ATTEMPTS):
        store.claim_next()
        after = store.fail(job.id, f"boom {attempt}")
        assert after.state == "queued", "a failure with attempts left goes back to the queue"

    store.claim_next()
    final = store.fail(job.id, "boom final")

    assert final.state == "failed"
    assert final.attempts == MAX_ATTEMPTS
    assert store.claim_next() is None  # permanently failed: never claimed again
    records = store.failures(job.id)
    assert [r.attempt for r in records] == [1, 2, 3]
    assert [r.error for r in records] == ["boom 1", "boom 2", "boom final"]


def test_permanent_failure_skips_retries(store: JobStore):
    job = store.submit("ingest", {"n": 1})
    store.claim_next()

    result = store.fail(job.id, "no such kind", permanent=True)

    assert result.state == "failed"


def test_approval_pauses_the_job_and_it_is_not_claimed(store: JobStore):
    job = store.submit("delete_index", {"n": 1})

    paused = store.request_approval(job.id, "touches the live index")

    assert paused.state == "needs_approval"
    assert paused.approval_reason == "touches the live index"
    assert store.claim_next() is None


def test_approved_job_is_claimable_and_marked_approved(store: JobStore):
    job = store.submit("delete_index", {"n": 1})
    store.request_approval(job.id, "needs a human")

    approved = store.approve(job.id)

    assert approved.state == "queued"
    assert approved.approved is True
    claimed = store.claim_next()
    assert claimed is not None and claimed.id == job.id


def test_running_job_that_needs_approval_gives_back_its_attempt(store: JobStore):
    job = store.submit("ingest", {"n": 1})
    store.claim_next()

    paused = store.request_approval(job.id, "check first")

    assert paused.attempts == 0


def test_rejected_job_becomes_failed_with_reason(store: JobStore):
    job = store.submit("delete_index", {"n": 1})
    store.request_approval(job.id, "needs a human")

    rejected = store.reject(job.id, "not today")

    assert rejected.state == "failed"
    assert rejected.last_error == "rejected: not today"
    assert store.claim_next() is None


def test_approve_or_reject_only_applies_to_paused_jobs(store: JobStore):
    job = store.submit("ingest", {"n": 1})

    with pytest.raises(InvalidTransition):
        store.approve(job.id)
    with pytest.raises(InvalidTransition):
        store.reject(job.id)


def test_list_jobs_filters_by_state(store: JobStore):
    a = store.submit("ingest", {"n": 1})
    store.submit("ingest", {"n": 2})
    store.claim_next()

    assert [j.id for j in store.list_jobs("running")] == [a.id]
    assert len(store.list_jobs("queued")) == 1
    assert len(store.list_jobs()) == 2


def test_unknown_job_id_returns_none_or_raises(store: JobStore):
    assert store.get(404) is None
    with pytest.raises(KeyError):
        store.request_approval(404, "nope")


# ---- worker ---------------------------------------------------------------


def test_run_once_returns_none_on_empty_queue(store: JobStore):
    assert run_once(store, {}) is None


def test_worker_success_completes_the_job(store: JobStore):
    store.submit("ingest", {"arxiv_id": "x"})

    def handler(payload: dict[str, Any]) -> dict[str, Any]:
        return {"seen": payload["arxiv_id"]}

    job = run_once(store, {"ingest": handler})

    assert job is not None
    assert job.state == "succeeded"
    assert job.result == {"seen": "x"}


def test_worker_records_handler_exception_and_retries(store: JobStore):
    store.submit("ingest", {"n": 1})

    def handler(payload: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("bad pdf")

    job = run_once(store, {"ingest": handler})  # must not raise

    assert job is not None
    assert job.state == "queued"
    assert job.last_error == "ValueError: bad pdf"


def test_worker_unknown_kind_fails_permanently(store: JobStore):
    store.submit("mystery", {"n": 1})

    job = run_once(store, {"ingest": lambda p: {}})

    assert job is not None
    assert job.state == "failed"
    assert "mystery" in (job.last_error or "")


def test_handler_must_return_a_dict(store: JobStore):
    store.submit("ingest", {"n": 1})

    job = run_once(store, {"ingest": lambda p: "not a dict"})  # type: ignore[arg-type,return-value]

    assert job is not None
    assert job.state == "queued"
    assert "must return a dict" in (job.last_error or "")


def test_approval_rule_pauses_then_approved_job_runs(store: JobStore):
    risky = store.submit("ingest", {"risky": True})
    ran: list[int] = []

    def rule(job: Any) -> str | None:
        return "risky payload" if job.payload.get("risky") else None

    def handler(payload: dict[str, Any]) -> dict[str, Any]:
        ran.append(1)
        return {}

    paused = run_once(store, {"ingest": handler}, approval_rules=rule)
    assert paused is not None and paused.state == "needs_approval"
    assert ran == []

    store.approve(risky.id)
    done = run_once(store, {"ingest": handler}, approval_rules=rule)

    assert done is not None and done.state == "succeeded"
    assert ran == [1]


def test_approval_rule_exception_is_recorded_not_raised(store: JobStore):
    store.submit("ingest", {"n": 1})

    def rule(job: Any) -> str | None:
        raise RuntimeError("rule broke")

    job = run_once(store, {"ingest": lambda p: {}}, approval_rules=rule)

    assert job is not None
    assert job.state == "queued"
    assert job.last_error == "RuntimeError: rule broke"


def test_run_until_empty_processes_everything_and_survives_failures(store: JobStore):
    store.submit("ingest", {"n": 1})
    store.submit("ingest", {"n": 2, "fail": True})
    store.submit("ingest", {"n": 3})

    def handler(payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("fail"):
            raise OSError("disk full")
        return {"n": payload["n"]}

    touched = run_until_empty(store, {"ingest": handler})

    states = {j.payload["n"]: j.state for j in store.list_jobs()}
    assert states == {1: "succeeded", 2: "failed", 3: "succeeded"}
    # The failing job was retried until its attempts ran out, then the loop stopped.
    assert len(touched) == 2 + MAX_ATTEMPTS
    assert store.list_jobs("queued") == []
