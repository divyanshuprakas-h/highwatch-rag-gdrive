import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from charset_normalizer import from_bytes
from docx import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class DocumentParseError(Exception):
    """Raised when a supported document cannot be parsed (corrupt, locked, etc.)."""

    def __init__(self, message: str, reason: str = "parse_error") -> None:
        super().__init__(message)
        self.reason = reason


class UnsupportedFileError(DocumentParseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, reason="unsupported_file_type")


class EmptyDocumentError(DocumentParseError):
    def __init__(self, message: str) -> None:
        super().__init__(message, reason="empty_document")


def _ocr_pdf(pdf_path: Path) -> str:
    """Render PDF pages to PNG via pdftoppm and run tesseract OCR."""
    pdftoppm = shutil.which("pdftoppm")
    tesseract = shutil.which("tesseract")
    if not pdftoppm or not tesseract:
        logger.warning("OCR tools (pdftoppm/tesseract) not found; skipping OCR for %s", pdf_path.name)
        return ""

    with tempfile.TemporaryDirectory() as tmpdir:
        prefix = Path(tmpdir) / "page"
        subprocess.run(
            [pdftoppm, "-png", "-r", "200", str(pdf_path), str(prefix)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        pages = sorted(Path(tmpdir).glob("page-*.png"))
        texts: list[str] = []
        for img in pages:
            res = subprocess.run(
                [tesseract, str(img), "stdout"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            page_text = res.stdout.decode("utf-8", errors="replace").strip()
            if page_text:
                texts.append(page_text)
        return "\n\n".join(texts)


def _extract_pdf(path: Path, enable_ocr: bool = True) -> str:
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentParseError(f"Failed to open PDF {path.name}: {exc}", reason="corrupt_pdf") from exc

    if reader.is_encrypted:
        raise DocumentParseError(
            f"PDF {path.name} is password-protected", reason="password_protected"
        )

    pages_text: list[str] = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        if txt.strip():
            pages_text.append(txt)

    combined = "\n\n".join(pages_text).strip()
    if len(combined) < 20 and enable_ocr:
        logger.info("Low/no text extracted from %s; attempting OCR fallback", path.name)
        try:
            ocr_text = _ocr_pdf(path).strip()
            if ocr_text:
                return ocr_text
        except Exception as exc:
            logger.warning("OCR failed for %s: %s", path.name, exc)
    return combined


def _extract_docx(path: Path) -> str:
    try:
        doc = Document(str(path))
    except Exception as exc:
        raise DocumentParseError(f"Failed to open DOCX {path.name}: {exc}", reason="corrupt_docx") from exc

    parts: list[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    return "\n\n".join(parts)


def _extract_text_file(path: Path) -> str:
    raw = path.read_bytes()
    if not raw:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        if len(raw) >= 512:
            best = from_bytes(raw).best()
            if best is not None:
                return str(best)
        try:
            return raw.decode("cp1252")
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace")


def extract_text(path: Path, enable_ocr: bool = True) -> str:
    """Extract raw text from PDF, DOCX, or TXT/MD files."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(f"Unsupported file extension '{ext}' for {path.name}")

    if path.stat().st_size == 0:
        raise EmptyDocumentError(f"Document {path.name} is 0 bytes")

    if ext == ".pdf":
        text = _extract_pdf(path, enable_ocr=enable_ocr)
    elif ext == ".docx":
        text = _extract_docx(path)
    else:
        text = _extract_text_file(path)

    if not text or not text.strip():
        raise EmptyDocumentError(f"No extractable text found in {path.name}")
    return text
