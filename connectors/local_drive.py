import hashlib
import mimetypes
import shutil
from datetime import datetime, timezone
from pathlib import Path

from connectors.base import BaseDriveConnector, DriveFile

EXTRA_MIMES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


class LocalDriveConnector(BaseDriveConnector):
    """Local filesystem Drive mirror for offline development, testing, and demos.

    Supports stable doc_ids (via optional .doc_id_map or relative path hashing) so
    incremental sync operations (edit with same doc_id, rename, delete) work
    identically to Google Drive.
    """

    def __init__(self, root_dir: Path, id_overrides: dict[str, str] | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.id_overrides = id_overrides or {}

    @staticmethod
    def _compute_md5(path: Path) -> str:
        hasher = hashlib.md5()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _doc_id_for_relpath(self, rel_path: str) -> str:
        if rel_path in self.id_overrides:
            return self.id_overrides[rel_path]
        digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16]
        return f"local_{digest}"

    async def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        base = self.root_dir / folder_id if folder_id else self.root_dir
        if not base.exists():
            raise FileNotFoundError(f"Local drive root not found: {base}")

        files: list[DriveFile] = []
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel = path.relative_to(self.root_dir)
            rel_str = rel.as_posix()
            folder = rel.parent.as_posix() if rel.parent != Path(".") else ""
            stat = path.stat()
            ext = path.suffix.lower()
            mime = EXTRA_MIMES.get(ext) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

            files.append(
                DriveFile(
                    doc_id=self._doc_id_for_relpath(rel_str),
                    file_name=path.name,
                    mime_type=mime,
                    modified_time=mtime,
                    md5_checksum=self._compute_md5(path),
                    size_bytes=stat.st_size,
                    folder=folder,
                    trashed=False,
                    is_google_doc=False,
                    web_view_link=f"file://{path.resolve()}",
                )
            )
        return files

    async def download_file(self, drive_file: DriveFile, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        rel_dir = self.root_dir / drive_file.folder if drive_file.folder else self.root_dir
        src_path = rel_dir / drive_file.file_name
        if not src_path.exists():
            raise FileNotFoundError(f"Local file not found: {src_path}")

        dest_path = dest_dir / f"{drive_file.doc_id}_{drive_file.file_name}"
        shutil.copy2(src_path, dest_path)
        return dest_path
