"""SQLite FTS5 index for SAG2."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .chunking import PDF_SUFFIXES, TEXT_SUFFIXES, chunk_body, index_text, match_query, read_document
from .config import Sag2Config

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    "target",
    ".cache",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
}
MAX_FILE_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class IndexStats:
    documents: int
    chunks: int
    added: int = 0
    updated: int = 0
    skipped: int = 0
    db_bytes: int = 0
    seconds: float = 0.0
    db_path: str = ""
    last_indexed: str = ""

    def as_dict(self) -> dict:
        return {
            "documents": self.documents,
            "chunks": self.chunks,
            "added": self.added,
            "updated": self.updated,
            "skipped": self.skipped,
            "dbBytes": self.db_bytes,
            "seconds": round(self.seconds, 3),
            "dbPath": self.db_path,
            "lastIndexed": self.last_indexed,
        }


class Sag2Index:
    """A local FTS5 index with incremental rebuilds.

    Connections are short-lived and per-operation, which keeps the class safe to
    call from the plugin host's event loop through ``asyncio.to_thread``.
    """

    def __init__(self, config: Sag2Config):
        self.config = config
        self.db_path = config.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    # -- connection / schema ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY,
                    path TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY,
                    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    heading TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    page INTEGER,
                    start_line INTEGER NOT NULL DEFAULT 1,
                    end_line INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, heading, body);
                """
            )

    # -- files -----------------------------------------------------------------------
    def _iter_files(self, paths: list[Path]) -> list[Path]:
        found: dict[str, Path] = {}
        for raw in paths:
            path = raw.expanduser()
            if not path.is_absolute():
                path = self.config.root / path
            path = path.resolve()
            if path.is_file():
                if path.suffix.lower() in TEXT_SUFFIXES | PDF_SUFFIXES:
                    found[str(path)] = path
                continue
            if not path.is_dir():
                continue
            for candidate in path.rglob("*"):
                if not candidate.is_file():
                    continue
                if any(part in SKIP_DIRS or part.startswith(".") for part in candidate.parts):
                    continue
                if candidate.suffix.lower() not in TEXT_SUFFIXES | PDF_SUFFIXES:
                    continue
                try:
                    if candidate.stat().st_size > MAX_FILE_BYTES:
                        continue
                except OSError:
                    continue
                found[str(candidate.resolve())] = candidate.resolve()
        return sorted(found.values(), key=lambda item: str(item))

    def _delete_document(self, connection: sqlite3.Connection, doc_id: int) -> None:
        ids = [row[0] for row in connection.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))]
        if ids:
            placeholders = ",".join("?" for _ in ids)
            connection.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({placeholders})", ids)
            connection.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        connection.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    # -- build -----------------------------------------------------------------------
    def index_paths(self, paths: list[str | Path], *, rebuild: bool = False) -> IndexStats:
        started = time.perf_counter()
        resolved = [Path(path) for path in paths]
        files = self._iter_files(resolved)
        added = updated = skipped = 0
        with self._connect() as connection:
            if rebuild:
                connection.executescript(
                    "DROP TABLE IF EXISTS chunks_fts; DROP TABLE IF EXISTS chunks; "
                    "DROP TABLE IF EXISTS documents; DROP TABLE IF EXISTS meta;"
                )
                self._ensure_schema()
            existing = {
                row["path"]: row for row in connection.execute("SELECT * FROM documents").fetchall()
            }
            for path in files:
                key = str(path)
                try:
                    stat = path.stat()
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                except OSError:
                    continue
                old = existing.get(key)
                if old and old["sha256"] == digest:
                    skipped += 1
                    continue
                try:
                    title, drafts = read_document(path, self.config.chunk_chars)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception:
                    continue
                if old:
                    self._delete_document(connection, int(old["id"]))
                    updated += 1
                else:
                    added += 1
                cursor = connection.execute(
                    "INSERT INTO documents(path, title, sha256, size, mtime) VALUES (?, ?, ?, ?, ?)",
                    (key, title, digest, stat.st_size, stat.st_mtime),
                )
                document_id = int(cursor.lastrowid)
                for ordinal, draft in enumerate(drafts):
                    cursor = connection.execute(
                        "INSERT INTO chunks(doc_id, ordinal, heading, text, page, start_line, end_line) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            document_id,
                            ordinal,
                            draft.heading,
                            draft.text,
                            draft.page,
                            draft.start_line,
                            draft.end_line,
                        ),
                    )
                    connection.execute(
                        "INSERT INTO chunks_fts(rowid, title, heading, body) VALUES (?, ?, ?, ?)",
                        (cursor.lastrowid, index_text(title), index_text(draft.heading), index_text(draft.text)),
                    )
                connection.commit()
            connection.execute(
                "INSERT INTO meta(key, value) VALUES('last_indexed', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (datetime.now(UTC).isoformat(timespec="seconds"),),
            )
            connection.execute(
                "INSERT INTO meta(key, value) VALUES('unit', 'file') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
            connection.commit()
        stats = self.stats()
        return IndexStats(
            documents=stats.documents,
            chunks=stats.chunks,
            added=added,
            updated=updated,
            skipped=skipped,
            db_bytes=stats.db_bytes,
            seconds=time.perf_counter() - started,
            db_path=stats.db_path,
            last_indexed=stats.last_indexed,
        )

    def index_documents(self, documents: list[dict], *, rebuild: bool = False) -> IndexStats:
        """Index in-memory documents (``path``/``title``/``text``).

        Useful for seeding a benchmark corpus (MuSiQue passages are already
        title+text rows) without materializing 11k files on disk.
        """

        started = time.perf_counter()
        added = 0
        with self._connect() as connection:
            if rebuild:
                connection.executescript(
                    "DROP TABLE IF EXISTS chunks_fts; DROP TABLE IF EXISTS chunks; "
                    "DROP TABLE IF EXISTS documents; DROP TABLE IF EXISTS meta;"
                )
                self._ensure_schema()
            for position, document in enumerate(documents):
                title = str(document.get("title") or f"document {position}").strip()
                text = str(document.get("text") or "")
                if not text.strip():
                    continue
                path = str(document.get("path") or f"corpus/{position}")
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                old = connection.execute("SELECT id FROM documents WHERE path = ?", (path,)).fetchone()
                if old:
                    self._delete_document(connection, int(old["id"]))
                cursor = connection.execute(
                    "INSERT INTO documents(path, title, sha256, size, mtime) VALUES (?, ?, ?, ?, ?)",
                    (path, title, digest, len(text.encode("utf-8")), time.time()),
                )
                document_id = int(cursor.lastrowid)
                for ordinal, draft in enumerate(chunk_body(text, self.config.chunk_chars)):
                    cursor = connection.execute(
                        "INSERT INTO chunks(doc_id, ordinal, heading, text, page, start_line, end_line) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (document_id, ordinal, draft.heading, draft.text, draft.page, draft.start_line, draft.end_line),
                    )
                    connection.execute(
                        "INSERT INTO chunks_fts(rowid, title, heading, body) VALUES (?, ?, ?, ?)",
                        (cursor.lastrowid, index_text(title), index_text(draft.heading), index_text(draft.text)),
                    )
                added += 1
            connection.execute(
                "INSERT INTO meta(key, value) VALUES('last_indexed', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (datetime.now(UTC).isoformat(timespec="seconds"),),
            )
            connection.execute(
                "INSERT INTO meta(key, value) VALUES('unit', 'document') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
            connection.commit()
        stats = self.stats()
        return IndexStats(
            documents=stats.documents,
            chunks=stats.chunks,
            added=added,
            db_bytes=stats.db_bytes,
            seconds=time.perf_counter() - started,
            db_path=stats.db_path,
            last_indexed=stats.last_indexed,
        )

    # -- queries ---------------------------------------------------------------------
    def search_bm25(self, query: str, limit: int = 100) -> list[dict]:
        expression = match_query(query)
        if not expression:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.doc_id, d.path, d.title, c.heading, c.text, c.page,
                       c.start_line, c.end_line, bm25(chunks_fts, 2.0, 2.0, 1.0) AS rank
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                JOIN documents d ON d.id = c.doc_id
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts, 2.0, 2.0, 1.0)
                LIMIT ?
                """,
                (expression, max(1, limit)),
            ).fetchall()
        return [self._row(row, position) for position, row in enumerate(rows)]

    def search_term(self, term: str, limit: int = 20, exclude: set[int] | None = None) -> list[dict]:
        escaped = term.replace('"', '""')
        expression = f'body:"{escaped}"'
        excluded = exclude or set()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.doc_id, d.path, d.title, c.heading, c.text, c.page,
                       c.start_line, c.end_line, bm25(chunks_fts, 2.0, 2.0, 1.0) AS rank
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                JOIN documents d ON d.id = c.doc_id
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts, 2.0, 2.0, 1.0)
                LIMIT ?
                """,
                (expression, max(1, limit + len(excluded))),
            ).fetchall()
        return [
            self._row(row, position)
            for position, row in enumerate(rows)
            if int(row["id"]) not in excluded
        ][:limit]

    def frequency(self, term: str) -> int:
        escaped = term.replace('"', '""')
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                (f'body:"{escaped}"',),
            ).fetchone()
        return int(row[0]) if row else 0

    def total_chunks(self) -> int:
        with self._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def search_terms(self, terms: list[str], limit_per_term: int, total: int, exclude: set[int]) -> list[dict]:
        buckets = [self.search_term(term, limit_per_term, exclude) for term in terms]
        merged: list[dict] = []
        seen: set[int] = set(exclude)
        position = 0
        while len(merged) < total and any(position < len(bucket) for bucket in buckets):
            for bucket in buckets:
                if position >= len(bucket):
                    continue
                candidate = bucket[position]
                if candidate["id"] in seen:
                    continue
                seen.add(candidate["id"])
                merged.append(candidate)
                if len(merged) >= total:
                    break
            position += 1
        return merged

    def _row(self, row: sqlite3.Row, position: int) -> dict:
        path = Path(row["path"])
        try:
            path = path.relative_to(self.config.root)
        except ValueError:
            pass
        return {
            "id": int(row["id"]),
            "doc_id": int(row["doc_id"]),
            "path": str(path),
            "title": row["title"],
            "heading": row["heading"],
            "text": row["text"],
            "page": row["page"],
            "start_line": int(row["start_line"]),
            "end_line": int(row["end_line"]),
            "bm25_rank": position,
            "bm25_score": -float(row["rank"]),
        }

    # -- stats -----------------------------------------------------------------------
    @property
    def unit(self) -> str:
        with self._connect() as connection:
            row = connection.execute("SELECT value FROM meta WHERE key = 'unit'").fetchone()
        return row["value"] if row else "file"

    def stats(self) -> IndexStats:
        with self._connect() as connection:
            documents = int(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunks = int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            row = connection.execute("SELECT value FROM meta WHERE key = 'last_indexed'").fetchone()
        size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return IndexStats(
            documents=documents,
            chunks=chunks,
            db_bytes=size,
            db_path=str(self.db_path),
            last_indexed=row["value"] if row else "",
        )

    def has_documents(self) -> bool:
        with self._connect() as connection:
            return bool(connection.execute("SELECT 1 FROM documents LIMIT 1").fetchone())

    def close(self) -> None:
        """Compatibility no-op: connections are per operation."""

    def __enter__(self) -> "Sag2Index":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def dump_stats(stats: IndexStats) -> str:
    return json.dumps(stats.as_dict(), ensure_ascii=False)
