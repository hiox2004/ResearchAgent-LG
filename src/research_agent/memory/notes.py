"""Personal notes the user writes for themselves, stored in a local SQLite file.

What: NotesStore saves, searches, lists and deletes short notes (up to 4000
characters each, with optional tags). Why: a single-user local tool needs memory
of its own, and SQLite needs no server. How it fits: notes are the USER'S OWN
text. They are never mixed into the eval corpus, the vector index, or the gold
set. Nothing in ingestion or evals reads this database, and this module must
never be imported by them.

Search uses SQLite's FTS5 full-text index, which ranks by BM25. If the SQLite
build lacks FTS5, the store falls back to a LIKE scan that ranks by how many
query words each note contains.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

MAX_TEXT_CHARS = 4000
MAX_TAGS = 20
MAX_TAG_CHARS = 50
MAX_RECALL_LIMIT = 50

_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    tags TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_FTS_SCHEMA = "CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(text, tags);"


class Note(BaseModel):
    """One saved note. created_at is an ISO 8601 timestamp in UTC."""

    id: int
    text: str
    tags: list[str] = Field(default_factory=list)
    created_at: str


# Concept: FTS5 is a compile-time option of SQLite. Most Python builds have it, but
# not all do. We probe for it once by creating (and dropping) a throwaway table,
# instead of guessing from the version number.
def _fts5_available(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("CREATE VIRTUAL TABLE temp.fts_probe USING fts5(x)")
    except sqlite3.OperationalError:
        return False
    conn.execute("DROP TABLE temp.fts_probe")
    return True


# Concept: a transaction groups several statements so they succeed or fail together.
# BEGIN IMMEDIATE takes the write lock up front, so two writers cannot interleave.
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


def _clean_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("note text must not be empty")
    if len(cleaned) > MAX_TEXT_CHARS:
        raise ValueError(f"note text is {len(cleaned)} characters; the limit is {MAX_TEXT_CHARS}")
    return cleaned


def _clean_tags(tags: list[str]) -> list[str]:
    # Tags are lowercased and de-duplicated, keeping first-seen order, so "Vector" and
    # "vector " count as the same tag.
    seen: dict[str, None] = {}
    for raw in tags:
        tag = raw.strip().lower()
        if not tag:
            continue
        if len(tag) > MAX_TAG_CHARS:
            raise ValueError(f"tag {tag[:20]!r}... is longer than {MAX_TAG_CHARS} characters")
        seen[tag] = None
    if len(seen) > MAX_TAGS:
        raise ValueError(f"a note can have at most {MAX_TAGS} tags")
    return list(seen)


def _query_terms(query: str) -> list[str]:
    # Concept: we keep only word characters. This drops punctuation and FTS operators
    # (AND, NOT, quotes, *), so user input cannot break or reshape the search syntax.
    terms: dict[str, None] = {}
    for match in re.findall(r"\w+", query.lower()):
        terms[match] = None
    return list(terms)


def _like_escape(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class NotesStore:
    """A SQLite-backed store of the user's personal notes.

    Concept: WAL (write-ahead logging) lets readers run while a writer is working, and
    it survives a crash without corrupting the file. The mode is stored in the file,
    so it is set once when the store is created.
    """

    def __init__(self, path: Path, use_fts: bool | None = None) -> None:
        """Open (or create) the notes database at `path`.

        use_fts=None means "use FTS5 when this SQLite build has it". Passing False
        forces the LIKE fallback, which the tests use to check both code paths.
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(_SCHEMA)
            self.fts_available = _fts5_available(conn)
            if self.fts_available:
                conn.execute(_FTS_SCHEMA)
        if use_fts is None:
            self.use_fts = self.fts_available
        elif use_fts and not self.fts_available:
            raise RuntimeError("FTS5 was requested but this SQLite build does not include it")
        else:
            self.use_fts = use_fts

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None: we run transactions ourselves with BEGIN/COMMIT.
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def save_note(self, text: str, tags: list[str] | None = None) -> Note:
        """Store a new note and return it with its id and creation time."""
        clean_text = _clean_text(text)
        clean_tags = _clean_tags(tags or [])
        created_at = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, _tx(conn):
            cur = conn.execute(
                "INSERT INTO notes (text, tags, created_at) VALUES (?, ?, ?)",
                (clean_text, json.dumps(clean_tags), created_at),
            )
            note_id = cur.lastrowid
            assert note_id is not None  # an INSERT always sets lastrowid
            if self.fts_available:
                # Concept: the FTS row shares its rowid with the notes row, so a
                # search hit can be joined back to the note in one step.
                conn.execute(
                    "INSERT INTO notes_fts (rowid, text, tags) VALUES (?, ?, ?)",
                    (note_id, clean_text, " ".join(clean_tags)),
                )
        return Note(id=note_id, text=clean_text, tags=clean_tags, created_at=created_at)

    def recall_notes(self, query: str, limit: int = 5) -> list[Note]:
        """Return the notes that best match `query`, best first.

        A query with no words (for example, only punctuation) returns an empty list.
        """
        if not 1 <= limit <= MAX_RECALL_LIMIT:
            raise ValueError(f"limit must be between 1 and {MAX_RECALL_LIMIT}")
        terms = _query_terms(query)
        if not terms:
            return []
        with closing(self._connect()) as conn:
            if self.use_fts:
                return self._recall_fts(conn, terms, limit)
            return self._recall_like(conn, terms, limit)

    def _recall_fts(self, conn: sqlite3.Connection, terms: list[str], limit: int) -> list[Note]:
        # OR between quoted words: a note matching any word is a candidate, and BM25
        # puts the notes that match more (and rarer) words first.
        match = " OR ".join(f'"{term}"' for term in terms)
        rows = conn.execute(
            """
            SELECT n.id, n.text, n.tags, n.created_at
            FROM notes_fts
            JOIN notes AS n ON n.id = notes_fts.rowid
            WHERE notes_fts MATCH ?
            ORDER BY bm25(notes_fts), n.id DESC
            LIMIT ?
            """,
            (match, limit),
        ).fetchall()
        return [_row_to_note(row) for row in rows]

    def _recall_like(self, conn: sqlite3.Connection, terms: list[str], limit: int) -> list[Note]:
        clauses = " OR ".join("(text LIKE ? ESCAPE '\\' OR tags LIKE ? ESCAPE '\\')" for _ in terms)
        params: list[str] = []
        for term in terms:
            pattern = f"%{_like_escape(term)}%"
            params.extend([pattern, pattern])
        rows = conn.execute(f"SELECT * FROM notes WHERE {clauses}", params).fetchall()

        # Score each candidate by how many distinct query words it contains.
        scored: list[tuple[int, Note]] = []
        for row in rows:
            note = _row_to_note(row)
            haystack = f"{note.text} {' '.join(note.tags)}".lower()
            hits = sum(1 for term in terms if re.search(rf"\b{re.escape(term)}", haystack))
            scored.append((hits, note))
        scored.sort(key=lambda pair: (-pair[0], -pair[1].id))
        return [note for _, note in scored[:limit]]

    def delete_note(self, note_id: int) -> bool:
        """Delete a note. Returns False if no note has that id."""
        with closing(self._connect()) as conn, _tx(conn):
            if self.fts_available:
                conn.execute("DELETE FROM notes_fts WHERE rowid = ?", (note_id,))
            cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            return cur.rowcount > 0

    def list_notes(self) -> list[Note]:
        """Return every note, newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM notes ORDER BY id DESC").fetchall()
        return [_row_to_note(row) for row in rows]


def _row_to_note(row: sqlite3.Row) -> Note:
    return Note(
        id=row["id"],
        text=row["text"],
        tags=json.loads(row["tags"]),
        created_at=row["created_at"],
    )
