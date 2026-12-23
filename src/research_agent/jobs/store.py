"""A durable, idempotent job queue for ingestion work, backed by SQLite.

What: JobStore submits jobs, claims them one at a time, and records their outcome.
Why: an ingestion step (download, parse, index) can be submitted twice, crash
midway, or need a person to approve it. The store guarantees that submitting the
same work twice creates one job, that two workers never claim the same job, and
that every failure is recorded. How it fits: worker.py runs handlers against jobs
from this store.

Job states:
  queued -> running -> succeeded
  running -> queued            (a failure with attempts left: retry)
  running -> failed            (a failure on the last attempt, or a permanent one)
  queued/running -> needs_approval -> queued   (approve)
  needs_approval -> failed     (reject)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

JobState = Literal["queued", "running", "needs_approval", "succeeded", "failed"]
JOB_STATES: tuple[JobState, ...] = ("queued", "running", "needs_approval", "succeeded", "failed")

# A job may be attempted this many times in total before it stays failed.
MAX_ATTEMPTS = 3

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ({", ".join(f"'{s}'" for s in JOB_STATES)})),
    attempts INTEGER NOT NULL DEFAULT 0,
    approved INTEGER NOT NULL DEFAULT 0,
    result TEXT,
    last_error TEXT,
    approval_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_state_id ON jobs (state, id);
CREATE TABLE IF NOT EXISTS job_failures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs (id),
    attempt INTEGER NOT NULL,
    error TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class Job(BaseModel):
    id: int
    kind: str
    payload: dict[str, Any]
    state: JobState
    attempts: int
    approved: bool = False
    result: dict[str, Any] | None = None
    last_error: str | None = None
    approval_reason: str | None = None
    created_at: str
    updated_at: str


class JobFailure(BaseModel):
    """One failed-document record: what went wrong, on which attempt."""

    job_id: int
    attempt: int
    error: str
    created_at: str


class InvalidTransition(Exception):
    """Raised when an operation is not allowed from the job's current state."""


# Concept: a transaction. BEGIN IMMEDIATE takes the write lock before the first read,
# so "find the next queued job" and "mark it running" happen as one step. Another
# process cannot slip in between and claim the same job.
@contextmanager
def _tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def _now() -> str:
    return datetime.now(UTC).isoformat()


# Concept: the idempotency key. Canonical JSON (sorted keys, no spaces) gives the same
# bytes for the same logical payload, so its SHA-256 is a stable fingerprint of the work.
def idempotency_key(kind: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"kind": kind, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class JobStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def submit(self, kind: str, payload: dict[str, Any]) -> Job:
        """Queue a job, or return the existing one if this exact work was already submitted.

        The existing job is returned whatever its state: a job that has already
        succeeded or failed is not queued again by a second submit.
        """
        if not kind:
            raise ValueError("job kind must not be empty")
        key = idempotency_key(kind, payload)
        now = _now()
        with closing(self._connect()) as conn, _tx(conn):
            # INSERT OR IGNORE does nothing when the key already exists, so a duplicate
            # submit is a harmless no-op. The SELECT then returns the original job.
            conn.execute(
                """
                INSERT OR IGNORE INTO jobs
                    (idempotency_key, kind, payload, state, created_at, updated_at)
                VALUES (?, ?, ?, 'queued', ?, ?)
                """,
                (key, kind, json.dumps(payload, sort_keys=True), now, now),
            )
            row = conn.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (key,)).fetchone()
            return _row_to_job(row)

    def get(self, job_id: int) -> Job | None:
        with closing(self._connect()) as conn:
            return _get(conn, job_id)

    def claim_next(self) -> Job | None:
        """Atomically move the oldest queued job to running and return it.

        Jobs needing approval are not queued, so they are never claimed until approved.
        Returns None when nothing is queued.
        """
        with closing(self._connect()) as conn, _tx(conn):
            row = conn.execute(
                "SELECT id FROM jobs WHERE state = 'queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE jobs SET state = 'running', attempts = attempts + 1, updated_at = ?
                WHERE id = ? AND state = 'queued'
                """,
                (_now(), row["id"]),
            )
            return _get(conn, row["id"])

    def complete(self, job_id: int, result: dict[str, Any]) -> Job:
        """Mark a running job as succeeded and store its result."""
        with closing(self._connect()) as conn, _tx(conn):
            _require_state(conn, job_id, ("running",))
            conn.execute(
                """
                UPDATE jobs SET state = 'succeeded', result = ?, last_error = NULL, updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(result, sort_keys=True), _now(), job_id),
            )
            job = _get(conn, job_id)
            assert job is not None
            return job

    def fail(self, job_id: int, error: str, *, permanent: bool = False) -> Job:
        """Record a failure. The job is retried until MAX_ATTEMPTS, then stays failed.

        permanent=True skips the retries, for errors that retrying cannot fix (such as
        a job kind with no handler). Every failure gets a JobFailure record.
        """
        now = _now()
        with closing(self._connect()) as conn, _tx(conn):
            row = _require_state(conn, job_id, ("running",))
            attempts = row["attempts"]
            conn.execute(
                "INSERT INTO job_failures (job_id, attempt, error, created_at) VALUES (?, ?, ?, ?)",
                (job_id, attempts, error, now),
            )
            new_state = "failed" if permanent or attempts >= MAX_ATTEMPTS else "queued"
            conn.execute(
                "UPDATE jobs SET state = ?, last_error = ?, updated_at = ? WHERE id = ?",
                (new_state, error, now, job_id),
            )
            job = _get(conn, job_id)
            assert job is not None
            return job

    def request_approval(self, job_id: int, reason: str) -> Job:
        """Pause a queued or running job until a person approves or rejects it.

        A running job gives back the attempt it had claimed, because the work never started.
        """
        if not reason.strip():
            raise ValueError("an approval reason is required")
        with closing(self._connect()) as conn, _tx(conn):
            row = _require_state(conn, job_id, ("queued", "running"))
            attempts = row["attempts"] - 1 if row["state"] == "running" else row["attempts"]
            conn.execute(
                """
                UPDATE jobs SET state = 'needs_approval', attempts = ?, approval_reason = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (attempts, reason, _now(), job_id),
            )
            job = _get(conn, job_id)
            assert job is not None
            return job

    def approve(self, job_id: int) -> Job:
        """Let a paused job run. It goes back to the queue, marked approved."""
        with closing(self._connect()) as conn, _tx(conn):
            _require_state(conn, job_id, ("needs_approval",))
            conn.execute(
                "UPDATE jobs SET state = 'queued', approved = 1, updated_at = ? WHERE id = ?",
                (_now(), job_id),
            )
            job = _get(conn, job_id)
            assert job is not None
            return job

    def reject(self, job_id: int, reason: str = "rejected by reviewer") -> Job:
        """Refuse a paused job. It becomes failed, with the reason recorded."""
        now = _now()
        error = f"rejected: {reason}"
        with closing(self._connect()) as conn, _tx(conn):
            row = _require_state(conn, job_id, ("needs_approval",))
            conn.execute(
                "INSERT INTO job_failures (job_id, attempt, error, created_at) VALUES (?, ?, ?, ?)",
                (job_id, row["attempts"], error, now),
            )
            conn.execute(
                "UPDATE jobs SET state = 'failed', last_error = ?, updated_at = ? WHERE id = ?",
                (error, now, job_id),
            )
            job = _get(conn, job_id)
            assert job is not None
            return job

    def list_jobs(self, state: JobState | None = None) -> list[Job]:
        """All jobs in submission order, optionally only those in one state."""
        with closing(self._connect()) as conn:
            if state is None:
                rows = conn.execute("SELECT * FROM jobs ORDER BY id").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE state = ? ORDER BY id", (state,)
                ).fetchall()
            return [_row_to_job(row) for row in rows]

    def failures(self, job_id: int) -> list[JobFailure]:
        """The failure records for one job, one per failed attempt."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT job_id, attempt, error, created_at FROM job_failures "
                "WHERE job_id = ? ORDER BY id",
                (job_id,),
            ).fetchall()
        return [JobFailure(**dict(row)) for row in rows]


def _get(conn: sqlite3.Connection, job_id: int) -> Job | None:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row is not None else None


def _require_state(
    conn: sqlite3.Connection, job_id: int, allowed: tuple[JobState, ...]
) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise KeyError(f"no job with id {job_id}")
    if row["state"] not in allowed:
        raise InvalidTransition(
            f"job {job_id} is {row['state']!r}; this operation needs one of {list(allowed)}"
        )
    return row


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        kind=row["kind"],
        payload=json.loads(row["payload"]),
        state=row["state"],
        attempts=row["attempts"],
        approved=bool(row["approved"]),
        result=json.loads(row["result"]) if row["result"] is not None else None,
        last_error=row["last_error"],
        approval_reason=row["approval_reason"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
