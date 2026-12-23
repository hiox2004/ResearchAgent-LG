# ADR 004: SQLite, not Postgres, for notes and the job queue

## Status

Accepted, 2026-12-23.

## Context

The plan called for Postgres to hold the job queue and the personal notes. The
project is a single-user tool that runs on one machine. Its heavy data (papers and
vectors) already lives in local files and an embedded Qdrant. The notes are small (at
most 4000 characters each) and the queue is light. Nothing here needs concurrent
users, network access, or a server to keep running.

Postgres would add a server process, a connection string, credentials, a container or
installer step, and something to back up. Every test would need that server. All of
that is cost with no benefit for one user on one machine.

## Decision

Use the standard-library `sqlite3` module, one file per store
(`data/notes.sqlite3`, `data/jobs.sqlite3`), with no new dependency and no server.

- **WAL mode** (`PRAGMA journal_mode = WAL`). Readers do not block the writer, and a
  crash leaves the file consistent.
- **Write transactions use `BEGIN IMMEDIATE`.** Claiming a job (find the oldest queued
  row, mark it running) is one atomic step, so two workers cannot claim the same job.
- **Idempotency by key.** A job's key is the SHA-256 of its canonical JSON (kind plus
  payload, sorted keys). A `UNIQUE` column and `INSERT OR IGNORE` make a second
  submit return the first job.
- **Full-text search with FTS5** for notes, when the SQLite build has it. A LIKE scan
  is the fallback, so the store works on any build.
- The SQL is ordinary SQL (no SQLite-only types beyond FTS5). Moving to Postgres later
  means changing the connection and a few placeholder styles, not the design.

## Consequences

- Zero infrastructure: `uv run pytest` runs the store tests against real files in a
  temporary folder.
- One writer at a time. This is acceptable for one user. If several processes ever
  write heavily, the `BEGIN IMMEDIATE` lock will make them wait, and that is the signal
  to move the queue to Postgres.
- Notes are the user's own text. They are kept in their own database and are never
  read by ingestion, the eval corpus, or the vector index.
- Backups are a file copy (with WAL, copy the `-wal` file too, or checkpoint first).

## Alternatives considered

- **Postgres:** the plan's first choice. Robust for many writers, but needs a server
  and credentials for a single-user tool. Deferred until concurrency is a real need.
- **A message broker (Redis, RabbitMQ, Celery):** more moving parts than a queue of
  one user's ingestion jobs warrants.
- **JSON files:** no atomic claim and no safe concurrent writes. A crash in the middle
  of a write can corrupt the file.
- **In-memory queue:** lost on every restart, which defeats retries and approvals.
