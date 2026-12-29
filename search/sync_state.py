import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(slots=True)
class SyncedDocRecord:
    doc_id: str
    file_name: str
    folder: str
    mime_type: str
    modified_time: str
    md5_checksum: str | None
    content_hash: str
    status: str
    error_message: str | None
    chunk_count: int
    synced_at: str


class SyncStateStore:
    """SQLite state tracker enabling incremental Google Drive sync."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS synced_docs (
                    doc_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    folder TEXT NOT NULL DEFAULT '',
                    mime_type TEXT NOT NULL DEFAULT '',
                    modified_time TEXT NOT NULL DEFAULT '',
                    md5_checksum TEXT,
                    content_hash TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    error_message TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    synced_at TEXT NOT NULL
                )
                """
            )

    def get_all(self) -> dict[str, SyncedDocRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM synced_docs").fetchall()
            return {
                r["doc_id"]: SyncedDocRecord(
                    doc_id=r["doc_id"],
                    file_name=r["file_name"],
                    folder=r["folder"],
                    mime_type=r["mime_type"],
                    modified_time=r["modified_time"],
                    md5_checksum=r["md5_checksum"],
                    content_hash=r["content_hash"],
                    status=r["status"],
                    error_message=r["error_message"],
                    chunk_count=int(r["chunk_count"]),
                    synced_at=r["synced_at"],
                )
                for r in rows
            }

    def upsert(
        self,
        doc_id: str,
        file_name: str,
        folder: str,
        mime_type: str,
        modified_time: str,
        md5_checksum: str | None,
        content_hash: str,
        status: str,
        chunk_count: int = 0,
        error_message: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO synced_docs (
                    doc_id, file_name, folder, mime_type, modified_time,
                    md5_checksum, content_hash, status, error_message, chunk_count, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    file_name=excluded.file_name,
                    folder=excluded.folder,
                    mime_type=excluded.mime_type,
                    modified_time=excluded.modified_time,
                    md5_checksum=excluded.md5_checksum,
                    content_hash=excluded.content_hash,
                    status=excluded.status,
                    error_message=excluded.error_message,
                    chunk_count=excluded.chunk_count,
                    synced_at=excluded.synced_at
                """,
                (
                    doc_id,
                    file_name,
                    folder,
                    mime_type,
                    modified_time,
                    md5_checksum,
                    content_hash,
                    status,
                    error_message,
                    chunk_count,
                    now,
                ),
            )

    def delete(self, doc_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM synced_docs WHERE doc_id = ?", (doc_id,))

    def clear(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM synced_docs")
