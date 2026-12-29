import asyncio
import io
import logging
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from connectors.base import BaseDriveConnector, DriveFile

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class GoogleDriveConnector(BaseDriveConnector):
    """Real Google Drive API v3 connector supporting OAuth2 and Service Account auth."""

    def __init__(
        self,
        auth_mode: str = "oauth",
        service_account_file: str | None = None,
        oauth_credentials_file: str = "./credentials.json",
        oauth_token_file: str = "./token.json",
        default_folder_id: str | None = None,
        default_folder_name: str | None = None,
    ) -> None:
        self.auth_mode = auth_mode
        self.service_account_file = service_account_file
        self.oauth_credentials_file = oauth_credentials_file
        self.oauth_token_file = oauth_token_file
        self.default_folder_id = default_folder_id
        self.default_folder_name = default_folder_name
        self._service: Any = None

    def _authenticate_sync(self) -> Any:
        if self._service is not None:
            return self._service

        creds = None
        if self.auth_mode == "service_account":
            if not self.service_account_file or not Path(self.service_account_file).exists():
                raise FileNotFoundError(
                    f"Service account file not found: {self.service_account_file}"
                )
            creds = service_account.Credentials.from_service_account_file(
                self.service_account_file, scopes=SCOPES
            )
        else:
            token_path = Path(self.oauth_token_file)
            if token_path.exists():
                creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    if not Path(self.oauth_credentials_file).exists():
                        raise FileNotFoundError(
                            f"OAuth credentials file not found: {self.oauth_credentials_file}"
                        )
                    flow = InstalledAppFlow.from_client_secrets_file(
                        self.oauth_credentials_file, SCOPES
                    )
                    creds = flow.run_local_server(port=0)
                token_path.write_text(creds.to_json(), encoding="utf-8")

        self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def _resolve_folder_id_sync(self, service: Any, folder_id: str | None) -> str | None:
        if folder_id:
            return folder_id
        if self.default_folder_id:
            return self.default_folder_id
        if not self.default_folder_name:
            return None

        query = (
            f"mimeType = '{GOOGLE_FOLDER_MIME}' "
            f"and name = '{self.default_folder_name}' "
            "and trashed = false"
        )
        res = service.files().list(q=query, fields="files(id, name)", pageSize=5).execute()
        files = res.get("files", [])
        if not files:
            raise FileNotFoundError(
                f"Google Drive folder '{self.default_folder_name}' not found."
            )
        return files[0]["id"]

    def _list_folder_recursive_sync(
        self, service: Any, parent_id: str | None, prefix: str = ""
    ) -> list[DriveFile]:
        results: list[DriveFile] = []
        page_token: str | None = None
        query = "trashed = false"
        if parent_id:
            query = f"'{parent_id}' in parents and trashed = false"

        while True:
            resp = (
                service.files()
                .list(
                    q=query,
                    fields=(
                        "nextPageToken, files(id, name, mimeType, modifiedTime, "
                        "md5Checksum, size, trashed, webViewLink)"
                    ),
                    pageSize=100,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("files", []):
                mime = item.get("mimeType", "")
                name = item.get("name", "")
                if mime == GOOGLE_FOLDER_MIME:
                    sub_prefix = f"{prefix}/{name}" if prefix else name
                    results.extend(
                        self._list_folder_recursive_sync(service, item["id"], sub_prefix)
                    )
                    continue

                is_gdoc = mime == GOOGLE_DOC_MIME
                results.append(
                    DriveFile(
                        doc_id=item["id"],
                        file_name=name,
                        mime_type=mime,
                        modified_time=item.get("modifiedTime", ""),
                        md5_checksum=item.get("md5Checksum"),
                        size_bytes=int(item.get("size", 0) or 0),
                        folder=prefix,
                        trashed=bool(item.get("trashed", False)),
                        is_google_doc=is_gdoc,
                        web_view_link=item.get("webViewLink"),
                    )
                )

            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return results

    async def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        def _run() -> list[DriveFile]:
            service = self._authenticate_sync()
            target_id = self._resolve_folder_id_sync(service, folder_id)
            return self._list_folder_recursive_sync(service, target_id)

        return await asyncio.to_thread(_run)

    async def download_file(self, drive_file: DriveFile, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        safe_name = drive_file.file_name.replace("/", "_")
        if drive_file.is_google_doc and not safe_name.lower().endswith(".docx"):
            safe_name = f"{safe_name}.docx"
        dest_path = dest_dir / f"{drive_file.doc_id}_{safe_name}"

        def _run() -> Path:
            service = self._authenticate_sync()
            if drive_file.is_google_doc:
                request = service.files().export_media(
                    fileId=drive_file.doc_id, mimeType=DOCX_MIME
                )
            else:
                request = service.files().get_media(fileId=drive_file.doc_id)

            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            dest_path.write_bytes(fh.getvalue())
            return dest_path

        return await asyncio.to_thread(_run)
