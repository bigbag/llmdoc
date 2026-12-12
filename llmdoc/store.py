"""Store pages and their search index in one SQLite database."""

import hashlib
import re
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from .config import Config
from .fetcher import SourceBatch
from .indexer import chunk_ranges
from .models import (
    DocumentExcerptResult,
    DocumentResult,
    ExcerptItem,
    RefreshResult,
    SearchResultItem,
    SourceInfo,
    SourceRefreshStats,
)

APP_ID = 0x4C4C4D44
VERSION = 2

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "on",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
)


def _initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        candidate = Path(directory) / "index.sqlite3"
        with closing(sqlite3.connect(candidate)) as db:
            db.executescript(f"""
                PRAGMA journal_mode=WAL;
                PRAGMA application_id={APP_ID};
                PRAGMA user_version={VERSION};
                CREATE TABLE sources (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL, url TEXT NOT NULL,
                    last_updated TEXT, UNIQUE(name, url)
                );
                CREATE TABLE documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, source_id INTEGER NOT NULL REFERENCES sources,
                    url TEXT NOT NULL, title TEXT, content TEXT NOT NULL, content_hash BLOB NOT NULL,
                    UNIQUE(source_id, url)
                );
                CREATE VIRTUAL TABLE chunks USING fts5(
                    content, doc_id UNINDEXED, start_pos UNINDEXED, end_pos UNINDEXED,
                    tokenize='porter unicode61'
                );
            """)
        # Only the first initializer publishes. Never replace an open database.
        with suppress(FileExistsError):
            path.hardlink_to(candidate)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _upgrade_chunks(db: sqlite3.Connection) -> None:
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            return
        db.create_function("nfc", 1, _nfc)
        db.create_function("is_blank", 1, str.isspace)
        db.execute("DELETE FROM chunks WHERE is_blank(content)")
        db.execute("UPDATE chunks SET content=nfc(content) WHERE content!=nfc(content)")
        db.execute(f"PRAGMA user_version={VERSION}")


def _match(query: str) -> str:
    words = re.findall(r"[^\W_]+", _nfc(query))
    return " OR ".join(f'"{word}"' for word in words if word.lower() not in STOPWORDS)


class _Hit(NamedTuple):
    rank: float
    priority: int
    url: str
    rowid: int


def _top_hits(rows: sqlite3.Cursor, limit: int) -> list[_Hit]:
    best: dict[str, _Hit] = {}
    cutoff = None
    for row in rows:
        hit = _Hit(*row)
        # FTS5 orders by rank only. Finish the last tie without storing the whole group.
        if cutoff is not None and hit.rank > cutoff.rank:
            break
        if cutoff is not None and hit >= cutoff:
            continue
        if hit.url in best:
            if hit >= best[hit.url]:
                continue
        elif cutoff is not None:
            del best[cutoff.url]
        best[hit.url] = hit
        if len(best) == limit:
            cutoff = max(best.values())
    return sorted(best.values())


class DocumentStore:
    def __init__(self, config: Config) -> None:
        self.path = Path(config.db_path).resolve()
        self._params = tuple(value for s in config.sources for value in (s.name, s.url))
        rows = ",".join(f"(?, ?, {i})" for i in range(len(config.sources)))
        configured = f"VALUES {rows}" if rows else "SELECT NULL, NULL, NULL WHERE 0"
        self._scope = f"""
            WITH configured(name, url, priority) AS ({configured}),
            active AS (
                SELECT c.*, s.id, s.last_updated FROM configured c
                LEFT JOIN sources s ON s.name=c.name AND s.url=c.url
            )
        """
        message = f"Not a compatible LLMDoc cache: {self.path}. Select a new path with LLMDOC_DB_PATH."
        try:
            if not self.path.exists():
                _initialize(self.path)
            with closing(sqlite3.connect(self.path)) as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if db.execute("PRAGMA application_id").fetchone()[0] != APP_ID or version not in (1, VERSION):
                    raise ValueError(message)
                db.execute("SELECT rowid FROM chunks LIMIT 0")
                if version == 1:
                    _upgrade_chunks(db)
        except sqlite3.OperationalError as exc:
            if "no such module: fts5" in str(exc):
                raise RuntimeError("LLMDoc needs SQLite with FTS5 enabled") from exc
            raise
        except sqlite3.DatabaseError as exc:
            raise ValueError(message) from exc

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def _stats(self, db: sqlite3.Connection) -> list[SourceInfo]:
        rows = db.execute(
            self._scope
            + """
            SELECT a.name, a.url, a.last_updated, count(d.id) AS doc_count
            FROM active a LEFT JOIN documents d ON d.source_id=a.id
            GROUP BY a.priority ORDER BY a.priority
        """,
            self._params,
        )
        return [SourceInfo(**row) for row in rows]

    def stats(self) -> list[SourceInfo]:
        with self._transaction() as db:
            return self._stats(db)

    def _counts(self, db: sqlite3.Connection) -> tuple[int, int]:
        row = db.execute(
            self._scope
            + """
            , pages AS (SELECT d.id FROM documents d JOIN active a ON a.id=d.source_id)
            SELECT (SELECT count(*) FROM pages), count(*) FROM chunks WHERE doc_id IN (SELECT id FROM pages)
        """,
            self._params,
        ).fetchone()
        return row[0], row[1]

    def counts(self) -> tuple[int, int]:
        with self._transaction() as db:
            return self._counts(db)

    @staticmethod
    def _update_source(db: sqlite3.Connection, batch: SourceBatch) -> bool:
        source = batch.source
        key = (source.name, source.url)
        db.execute("INSERT OR IGNORE INTO sources(name, url) VALUES (?, ?)", key)
        source_id = db.execute("SELECT id FROM sources WHERE name=? AND url=?", key).fetchone()[0]
        existing = {
            row["url"]: row
            for row in db.execute("SELECT id, url, title, content_hash FROM documents WHERE source_id=?", (source_id,))
        }
        obsolete = False
        for page in batch.documents:
            digest = hashlib.sha256(page.content.encode()).digest()
            old = existing.pop(page.url, None)
            if old and old["content_hash"] == digest:
                if old["title"] != page.title:
                    db.execute("UPDATE documents SET title=? WHERE id=?", (page.title, old["id"]))
                continue

            # A replacement gets a new ID so one delete can remove all obsolete chunks.
            obsolete |= old is not None
            doc_id = db.execute(
                "INSERT OR REPLACE INTO documents(source_id, url, title, content, content_hash) VALUES (?,?,?,?,?)",
                (source_id, page.url, page.title, page.content, digest),
            ).lastrowid
            db.executemany(
                "INSERT INTO chunks(content, doc_id, start_pos, end_pos) VALUES (?,?,?,?)",
                ((_nfc(page.content[start:end]), doc_id, start, end) for start, end in chunk_ranges(page.content)),
            )
        if not batch.errors:
            if existing:
                db.executemany("DELETE FROM documents WHERE id=?", ((row["id"],) for row in existing.values()))
                obsolete = True
            db.execute("UPDATE sources SET last_updated=? WHERE id=?", (datetime.now(UTC).isoformat(), source_id))
        return obsolete

    def publish(self, batches: list[SourceBatch]) -> RefreshResult:
        with self._transaction(write=True) as db:
            obsolete = False
            for batch in batches:
                if batch.documents:
                    obsolete |= self._update_source(db, batch)
            if obsolete:
                db.execute("DELETE FROM chunks WHERE doc_id NOT IN (SELECT id FROM documents)")
            stats = {(s.name, s.url): s.doc_count for s in self._stats(db)}
            documents, chunks = self._counts(db)
            return RefreshResult(
                refreshed_count=sum(len(b.documents) for b in batches),
                indexed_documents=documents,
                indexed_chunks=chunks,
                sources=[
                    SourceRefreshStats(
                        name=b.source.name,
                        url=b.source.url,
                        doc_count=stats[b.source.name, b.source.url],
                        errors=len(b.errors),
                    )
                    for b in batches
                ],
                errors=[error for b in batches for error in b.errors] or None,
            )

    def search(self, query: str, limit: int, source: str | None) -> list[SearchResultItem]:
        match = _match(query)
        if not match or limit <= 0:
            return []
        with self._transaction() as db:
            rows = db.execute(
                self._scope
                + """
                SELECT chunks.rank, a.priority, d.url, chunks.rowid
                FROM chunks JOIN documents d ON d.id=chunks.doc_id JOIN active a ON a.id=d.source_id
                WHERE chunks MATCH ? AND (? IS NULL OR a.name=?)
                ORDER BY chunks.rank
            """,
                (*self._params, match, source, source),
            )
            results = []
            for hit in _top_hits(rows, limit):
                title, name, source_url, doc_id, start, length, text = db.execute(
                    """
                    SELECT d.title, s.name, s.url, d.id, c.start_pos, c.end_pos - c.start_pos,
                           substr(d.content, c.start_pos + 1, min(200, c.end_pos - c.start_pos))
                    FROM chunks c JOIN documents d ON d.id=c.doc_id JOIN sources s ON s.id=d.source_id
                    WHERE c.rowid=?
                    """,
                    (hit.rowid,),
                ).fetchone()
                # SQLite substr stops at an embedded NUL, even before the requested range.
                if len(text) < min(200, length):
                    content = db.execute("SELECT content FROM documents WHERE id=?", (doc_id,)).fetchone()[0]
                    text = content[start : start + min(200, length)]
                results.append(
                    SearchResultItem(
                        url=hit.url,
                        title=title or "Untitled",
                        source=name,
                        source_url=source_url,
                        snippet=text + ("..." if length > 200 else ""),
                        score=-hit.rank,
                    )
                )
            return results

    def _page(self, db: sqlite3.Connection, url: str) -> sqlite3.Row:
        row: sqlite3.Row | None = db.execute(
            self._scope
            + """
            SELECT d.id, d.content, d.title, a.name, a.url AS source_url
            FROM documents d JOIN active a ON a.id=d.source_id
            WHERE d.url=? ORDER BY a.priority LIMIT 1
        """,
            (*self._params, url),
        ).fetchone()
        if row is None:
            raise LookupError(f"Document not found: {url}")
        return row

    def get_doc(self, url: str, offset: int, limit: int) -> DocumentResult:
        with self._transaction() as db:
            row = self._page(db, url)
        text = row["content"]
        page = text[offset : offset + limit]
        return DocumentResult(
            url=url,
            title=row["title"] or "Untitled",
            source=row["name"],
            source_url=row["source_url"],
            content=page,
            offset=offset,
            length=len(page),
            total_length=len(text),
            has_more=offset + len(page) < len(text),
        )

    def get_doc_excerpt(self, url: str, query: str, max_chunks: int, context_chars: int) -> DocumentExcerptResult:
        with self._transaction() as db:
            row = self._page(db, url)
            text = row["content"]
            match = _match(query)
            excerpts = []
            if match:
                for left, right, rank in db.execute(
                    "SELECT start_pos, end_pos, rank FROM chunks WHERE chunks MATCH ? AND doc_id=? ORDER BY rank, rowid LIMIT ?",
                    (match, row["id"], max_chunks),
                ):
                    start = max(0, left - context_chars)
                    end = min(len(text), right + context_chars)
                    excerpts.append(ExcerptItem(content=text[start:end], start_pos=start, end_pos=end, score=-rank))
            if not excerpts:
                raise LookupError(f"No relevant excerpts found for query: {query}")
            return DocumentExcerptResult(
                url=url,
                title=row["title"] or "Untitled",
                source=row["name"],
                source_url=row["source_url"],
                total_length=len(text),
                excerpts=excerpts,
            )
