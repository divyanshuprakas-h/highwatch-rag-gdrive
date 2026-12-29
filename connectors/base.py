from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class DriveFile:
    """Represents a file discovered in Google Drive (or a local Drive mirror)."""

    doc_id: str
    file_name: str
    mime_type: str
    modified_time: str
    md5_checksum: str | None = None
    size_bytes: int = 0
    folder: str = ""
    trashed: bool = False
    is_google_doc: bool = False
    web_view_link: str | None = None


class BaseDriveConnector(ABC):
    """Abstract connector for listing and downloading Drive documents."""

    @abstractmethod
    async def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        """Return all non-folder files under the configured root or folder_id."""

    @abstractmethod
    async def download_file(self, drive_file: DriveFile, dest_dir: Path) -> Path:
        """Download or export a DriveFile into dest_dir and return the local path."""
