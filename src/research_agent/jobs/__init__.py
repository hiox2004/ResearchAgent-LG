"""Ingestion job queue: idempotent submit, atomic claim, retries and human approval.

What: JobStore (store.py) keeps jobs in a local SQLite file, and run_once and
run_until_empty (worker.py) process them. Why: ingestion steps can fail halfway, be
submitted twice, or need a person to sign off. A durable queue makes each of those
safe. How it fits: a single-user local tool needs no broker, so the queue lives in
the same SQLite technology as the notes store (see ADR 004).
"""
