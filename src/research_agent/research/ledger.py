"""The research ledger: a SQLite memory of one research session's sources, findings and questions.

What: ResearchLedger stores sessions, sources (things a quote can be checked against), findings
(a claim plus its quote and verification result), open questions and per-tool output sizes.
Why: a stateless search call forgets everything between steps, so Claude re-reads the same raw
results and spends tokens twice. A ledger lets the next step ask "what do we already know?"
instead. How it fits: models.py defines the shapes; verify.py decides `verified` and `failures`
before a finding is added; brief.py and tools.py read the ledger back out; the verification
gate lives outside this file, so the ledger only stores what it is given.

Concept: the ledger keeps Claude's CLAIMS, not facts about the world. Storing a finding never
checks it. Its `verified` flag is set by the gate before the call, and this module only records
it. Deduplication uses a normalized quote, so the same evidence is not stored twice under two
spellings of the same quote.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args
from uuid import uuid4

from research_agent.provenance.quote_match import normalize
from research_agent.research.models import (
    MAX_GOAL_CHARS,
    MAX_QUESTION_CHARS,
    Finding,
    OpenQuestion,
    Session,
    Source,
    Stance,
)

MAX_SEARCH_LIMIT = 50
_VALID_STANCES: tuple[str, ...] = get_args(Stance)

# Concept: the schema. Each table is created with IF NOT EXISTS, so opening an existing file is
# a no-op. The UNIQUE constraint on findings is the dedupe rule enforced by the database itself,
# so two writers cannot both insert the same evidence.
_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        goal TEXT NOT NULL,
        created_at TEXT NOT NULL,
        closed_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sources (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        title TEXT NOT NULL,
        url TEXT,
        arxiv_id TEXT,
        sha256 TEXT,
        snapshot_path TEXT,
        fetched_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS findings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        claim TEXT NOT NULL,
        quote TEXT NOT NULL,
        quote_norm TEXT NOT NULL,
        page INTEGER,
        stance TEXT NOT NULL,
        verified INTEGER NOT NULL,
        failures TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE (session_id, source_id, quote_norm)
    )
    """,
    "CREATE INDEX IF NOT EXISTS findings_by_session ON findings (session_id)",
    """
    CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        text TEXT NOT NULL,
        text_norm TEXT NOT NULL,
        resolved INTEGER NOT NULL DEFAULT 0,
        resolution TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS questions_by_session ON questions (session_id)",
    """
    CREATE TABLE IF NOT EXISTS usage (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        tool TEXT NOT NULL,
        out_chars INTEGER NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS usage_by_session ON usage (session_id)",
)

_FTS_SCHEMA = "CREATE VIRTUAL TABLE IF NOT EXISTS findings_fts USING fts5(claim);"


class LedgerError(ValueError):
    """A ledger call broke a rule: unknown id, empty text, or a value out of range."""


# Concept: FTS5 is an optional SQLite feature, so we probe for it by creating a throwaway table.
# The probe is a module-level function so the tests can replace it and exercise the LIKE path.
def _fts5_available(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("CREATE VIRTUAL TABLE temp.ledger_fts_probe USING fts5(x)")
    except sqlite3.OperationalError:
        return False
    conn.execute("DROP TABLE temp.ledger_fts_probe")
    return True


# Concept: a transaction groups statements so they all land or none do. BEGIN IMMEDIATE takes
# the write lock first, so a check-then-insert (such as the dedupe check) cannot race another
# writer between the check and the insert.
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
    return datetime.now(UTC).isoformat(timespec="seconds")


def _clean_required(value: str, label: str, limit: int) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise LedgerError(f"{label} must not be empty")
    if len(cleaned) > limit:
        raise LedgerError(f"{label} is {len(cleaned)} characters; the limit is {limit}")
    return cleaned


def _query_terms(query: str) -> list[str]:
    # Concept: keep only word characters. This drops punctuation and FTS operators (AND, NOT,
    # quotes, *), so a query cannot change the shape of the search.
    terms: dict[str, None] = {}
    for match in re.findall(r"\w+", query.lower()):
        terms[match] = None
    return list(terms)


def _like_escape(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_to_session(row: sqlite3.Row) -> Session:
    return Session(
        id=row["id"],
        goal=row["goal"],
        created_at=row["created_at"],
        closed_at=row["closed_at"],
    )


def _row_to_source(row: sqlite3.Row) -> Source:
    return Source(
        id=row["id"],
        kind=row["kind"],
        title=row["title"],
        url=row["url"],
        arxiv_id=row["arxiv_id"],
        sha256=row["sha256"],
        snapshot_path=row["snapshot_path"],
        fetched_at=row["fetched_at"],
    )


def _row_to_finding(row: sqlite3.Row) -> Finding:
    return Finding(
        id=row["id"],
        session_id=row["session_id"],
        source_id=row["source_id"],
        claim=row["claim"],
        quote=row["quote"],
        page=row["page"],
        stance=row["stance"],
        # Concept: SQLite has no boolean type, so `verified` is stored as 0 or 1.
        verified=bool(row["verified"]),
        failures=json.loads(row["failures"]),
        created_at=row["created_at"],
    )


def _row_to_question(row: sqlite3.Row) -> OpenQuestion:
    return OpenQuestion(
        id=row["id"],
        session_id=row["session_id"],
        text=row["text"],
        resolved=bool(row["resolved"]),
        resolution=row["resolution"],
        created_at=row["created_at"],
    )


class ResearchLedger:
    """A SQLite-backed memory of research sessions.

    Concept: every method opens its own short-lived connection, the same pattern as NotesStore.
    WAL mode lets readers run while a writer is working, and it is stored in the file, so it is
    set once when the ledger is created.
    """

    def __init__(self, path: Path) -> None:
        """Open (or create) the ledger database at `path`, creating its tables if needed."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            for statement in _SCHEMA:
                conn.execute(statement)
            # Concept: the FTS index is only created when this SQLite build supports it. If it
            # is missing, search_claims uses the LIKE fallback instead.
            self.fts_available = _fts5_available(conn)
            if self.fts_available:
                conn.execute(_FTS_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None: transactions are managed by _tx with explicit BEGIN/COMMIT.
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    # ----- sessions -----

    def open_session(self, goal: str) -> Session:
        """Start a research session for `goal` and return it with its new id."""
        clean_goal = _clean_required(goal, "goal", MAX_GOAL_CHARS)
        session = Session(
            id=uuid4().hex[:12],
            goal=clean_goal,
            created_at=_now(),
        )
        with closing(self._connect()) as conn, _tx(conn):
            conn.execute(
                "INSERT INTO sessions (id, goal, created_at, closed_at) VALUES (?, ?, ?, NULL)",
                (session.id, session.goal, session.created_at),
            )
        return session

    def get_session(self, session_id: str) -> Session | None:
        """Return the session with this id, or None if there is none."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return _row_to_session(row) if row is not None else None

    def close_session(self, session_id: str) -> Session:
        """Mark a session as closed and return it. Closing twice keeps the first closed time."""
        with closing(self._connect()) as conn, _tx(conn):
            # Concept: COALESCE keeps an existing closed_at, so closing an already-closed
            # session does not move its end time.
            cur = conn.execute(
                "UPDATE sessions SET closed_at = COALESCE(closed_at, ?) WHERE id = ?",
                (_now(), session_id),
            )
            if cur.rowcount == 0:
                raise LedgerError(f"unknown session {session_id!r}")
        session = self.get_session(session_id)
        assert session is not None  # the UPDATE above just matched this row
        return session

    # ----- sources -----

    def add_source(self, source: Source) -> Source:
        """Store a source. A source with an id already stored is ignored and the stored row wins."""
        with closing(self._connect()) as conn, _tx(conn):
            # Concept: INSERT OR IGNORE makes adding the same source twice harmless. The id is
            # a content hash for web sources, so the same page always lands on the same row.
            conn.execute(
                """
                INSERT OR IGNORE INTO sources
                    (id, kind, title, url, arxiv_id, sha256, snapshot_path, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source.id,
                    source.kind,
                    source.title,
                    source.url,
                    source.arxiv_id,
                    source.sha256,
                    source.snapshot_path,
                    source.fetched_at,
                ),
            )
            row = conn.execute("SELECT * FROM sources WHERE id = ?", (source.id,)).fetchone()
        return _row_to_source(row)

    def get_source(self, source_id: str) -> Source | None:
        """Return the source with this id, or None if it is not stored."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        return _row_to_source(row) if row is not None else None

    # ----- findings -----

    def add_finding(self, finding: Finding) -> tuple[Finding, bool]:
        """Store a finding. Returns (stored, True), or (existing, False) for a duplicate.

        A duplicate is the same session, source and normalized quote. The existing row is
        returned unchanged, even if the new claim or stance differs.
        """
        quote_norm = normalize(finding.quote)
        with closing(self._connect()) as conn, _tx(conn):
            if (
                conn.execute(
                    "SELECT 1 FROM sessions WHERE id = ?", (finding.session_id,)
                ).fetchone()
                is None
            ):
                raise LedgerError(f"unknown session {finding.session_id!r}")
            # Concept: the dedupe check runs inside the write transaction. Checking before
            # taking the lock would let two writers both see "no duplicate" and both insert.
            existing = conn.execute(
                """
                SELECT * FROM findings
                WHERE session_id = ? AND source_id = ? AND quote_norm = ?
                """,
                (finding.session_id, finding.source_id, quote_norm),
            ).fetchone()
            if existing is not None:
                return _row_to_finding(existing), False
            cur = conn.execute(
                """
                INSERT INTO findings
                    (session_id, source_id, claim, quote, quote_norm, page, stance,
                     verified, failures, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    finding.session_id,
                    finding.source_id,
                    finding.claim,
                    finding.quote,
                    quote_norm,
                    finding.page,
                    finding.stance,
                    1 if finding.verified else 0,
                    json.dumps(finding.failures),
                    finding.created_at,
                ),
            )
            new_id = cur.lastrowid
            assert new_id is not None  # an INSERT always sets lastrowid
            if self.fts_available:
                # Concept: the FTS row shares its rowid with the findings row, so a search hit
                # can be joined back to the finding in one step.
                conn.execute(
                    "INSERT INTO findings_fts (rowid, claim) VALUES (?, ?)",
                    (new_id, finding.claim),
                )
        return finding.model_copy(update={"id": new_id}), True

    def set_stance(self, finding_id: int, stance: Stance) -> Finding:
        """Change a finding's stance and return the updated finding."""
        if stance not in _VALID_STANCES:
            raise LedgerError(f"stance must be one of {', '.join(_VALID_STANCES)}")
        with closing(self._connect()) as conn, _tx(conn):
            cur = conn.execute("UPDATE findings SET stance = ? WHERE id = ?", (stance, finding_id))
            if cur.rowcount == 0:
                raise LedgerError(f"unknown finding {finding_id}")
            row = conn.execute("SELECT * FROM findings WHERE id = ?", (finding_id,)).fetchone()
        return _row_to_finding(row)

    def findings(
        self,
        session_id: str,
        *,
        verified: bool | None = None,
        stance: Stance | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Finding]:
        """Return a session's findings in insertion order, optionally filtered."""
        where, params = _finding_filter(session_id, verified, stance)
        sql = f"SELECT * FROM findings WHERE {where} ORDER BY id ASC"
        # Concept: SQLite treats LIMIT -1 as "no limit", which lets OFFSET work without a limit.
        sql += " LIMIT ? OFFSET ?"
        params += [-1 if limit is None else limit, offset]
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_finding(row) for row in rows]

    def count_findings(
        self,
        session_id: str,
        *,
        verified: bool | None = None,
        stance: Stance | None = None,
    ) -> int:
        """Count a session's findings that match the same filters as `findings`."""
        where, params = _finding_filter(session_id, verified, stance)
        with closing(self._connect()) as conn:
            row = conn.execute(
                f"SELECT COUNT(*) AS n FROM findings WHERE {where}", params
            ).fetchone()
        return int(row["n"])

    def search_claims(
        self,
        session_id: str,
        query: str,
        limit: int = 5,
        *,
        verified_only: bool = False,
    ) -> list[Finding]:
        """Find this session's findings whose claim matches the query words, best match first.

        A query with no words returns an empty list. The words are OR-ed, so a finding matching
        any of them is a candidate.
        """
        if not 1 <= limit <= MAX_SEARCH_LIMIT:
            raise LedgerError(f"limit must be between 1 and {MAX_SEARCH_LIMIT}")
        terms = _query_terms(query)
        if not terms:
            return []
        with closing(self._connect()) as conn:
            if self.fts_available:
                return self._search_fts(conn, session_id, terms, limit, verified_only)
            return self._search_like(conn, session_id, terms, limit, verified_only)

    def _search_fts(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        terms: list[str],
        limit: int,
        verified_only: bool,
    ) -> list[Finding]:
        # Concept: each term is double-quoted, so FTS treats it as a plain word. BM25 ranks
        # findings that contain more (and rarer) query words first.
        match = " OR ".join(f'"{term}"' for term in terms)
        verified_clause = " AND f.verified = 1" if verified_only else ""
        rows = conn.execute(
            f"""
            SELECT f.*
            FROM findings_fts
            JOIN findings AS f ON f.id = findings_fts.rowid
            WHERE findings_fts MATCH ? AND f.session_id = ?{verified_clause}
            ORDER BY bm25(findings_fts), f.id DESC
            LIMIT ?
            """,
            (match, session_id, limit),
        ).fetchall()
        return [_row_to_finding(row) for row in rows]

    def _search_like(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        terms: list[str],
        limit: int,
        verified_only: bool,
    ) -> list[Finding]:
        # Concept: the fallback for builds without FTS5. It narrows with LIKE, then ranks by how
        # many distinct query words appear as word starts, the same scoring NotesStore uses.
        clauses = " OR ".join("claim LIKE ? ESCAPE '\\'" for _ in terms)
        params: list[Any] = [f"%{_like_escape(term)}%" for term in terms]
        verified_clause = " AND verified = 1" if verified_only else ""
        rows = conn.execute(
            f"SELECT * FROM findings WHERE session_id = ? AND ({clauses}){verified_clause}",
            [session_id, *params],
        ).fetchall()
        scored: list[tuple[int, Finding]] = []
        for row in rows:
            finding = _row_to_finding(row)
            hits = sum(
                1 for term in terms if re.search(rf"\b{re.escape(term)}", finding.claim.lower())
            )
            scored.append((hits, finding))
        scored.sort(key=lambda pair: (-pair[0], -(pair[1].id or 0)))
        return [finding for _, finding in scored[:limit]]

    # ----- open questions -----

    def add_question(self, session_id: str, text: str) -> OpenQuestion:
        """Record an open sub-question. An unresolved question with the same text is returned."""
        clean_text = _clean_required(text, "question", MAX_QUESTION_CHARS)
        text_norm = normalize(clean_text)
        with closing(self._connect()) as conn, _tx(conn):
            if (
                conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
                is None
            ):
                raise LedgerError(f"unknown session {session_id!r}")
            existing = conn.execute(
                """
                SELECT * FROM questions
                WHERE session_id = ? AND text_norm = ? AND resolved = 0
                ORDER BY id ASC LIMIT 1
                """,
                (session_id, text_norm),
            ).fetchone()
            if existing is not None:
                return _row_to_question(existing)
            cur = conn.execute(
                """
                INSERT INTO questions
                    (session_id, text, text_norm, resolved, resolution, created_at)
                VALUES (?, ?, ?, 0, NULL, ?)
                """,
                (session_id, clean_text, text_norm, _now()),
            )
            new_id = cur.lastrowid
            assert new_id is not None  # an INSERT always sets lastrowid
            row = conn.execute("SELECT * FROM questions WHERE id = ?", (new_id,)).fetchone()
        return _row_to_question(row)

    def resolve_question(self, question_id: int, resolution: str) -> OpenQuestion:
        """Close an open question with a short note on how it was answered."""
        clean_resolution = _clean_required(resolution, "resolution", MAX_QUESTION_CHARS)
        with closing(self._connect()) as conn, _tx(conn):
            row = conn.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
            if row is None:
                raise LedgerError(f"unknown question {question_id}")
            # Concept: a question is closed once. Overwriting its resolution would hide what the
            # first resolution said, so a second call is refused instead.
            if row["resolved"]:
                raise LedgerError(f"question {question_id} is already resolved")
            conn.execute(
                "UPDATE questions SET resolved = 1, resolution = ? WHERE id = ?",
                (clean_resolution, question_id),
            )
            row = conn.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
        return _row_to_question(row)

    def questions(self, session_id: str, *, resolved: bool | None = None) -> list[OpenQuestion]:
        """Return a session's questions in insertion order, optionally by resolved state."""
        sql = "SELECT * FROM questions WHERE session_id = ?"
        params: list[Any] = [session_id]
        if resolved is not None:
            sql += " AND resolved = ?"
            params.append(1 if resolved else 0)
        sql += " ORDER BY id ASC"
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_question(row) for row in rows]

    # ----- usage -----

    def record_usage(self, session_id: str, tool: str, out_chars: int) -> None:
        """Log how many characters one tool call returned, so a session's output can be totalled."""
        if out_chars < 0:
            raise LedgerError("out_chars must not be negative")
        with closing(self._connect()) as conn, _tx(conn):
            if (
                conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
                is None
            ):
                raise LedgerError(f"unknown session {session_id!r}")
            conn.execute(
                "INSERT INTO usage (session_id, tool, out_chars, created_at) VALUES (?, ?, ?, ?)",
                (session_id, tool, out_chars, _now()),
            )

    def usage_stats(self, session_id: str) -> dict[str, Any]:
        """Total the calls and output characters for a session, overall and per tool."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT tool, COUNT(*) AS calls, SUM(out_chars) AS out_chars
                FROM usage WHERE session_id = ?
                GROUP BY tool ORDER BY tool
                """,
                (session_id,),
            ).fetchall()
        by_tool = {
            row["tool"]: {"calls": row["calls"], "out_chars": row["out_chars"]} for row in rows
        }
        return {
            "calls": sum(entry["calls"] for entry in by_tool.values()),
            "out_chars": sum(entry["out_chars"] for entry in by_tool.values()),
            "by_tool": by_tool,
        }


def _finding_filter(
    session_id: str, verified: bool | None, stance: Stance | None
) -> tuple[str, list[Any]]:
    """Build the WHERE clause shared by `findings` and `count_findings`."""
    clauses = ["session_id = ?"]
    params: list[Any] = [session_id]
    if verified is not None:
        clauses.append("verified = ?")
        params.append(1 if verified else 0)
    if stance is not None:
        clauses.append("stance = ?")
        params.append(stance)
    return " AND ".join(clauses), params
