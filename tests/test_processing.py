from pathlib import Path
import pytest

from processing import (
    DocumentParseError,
    EmptyDocumentError,
    UnsupportedFileError,
    clean_text,
    extract_text,
)

SAMPLE_UPLOAD = Path(__file__).resolve().parent.parent / "sample_data" / "nimbus_sample_data" / "drive_upload"


def test_clean_text_normalizes_whitespace_and_control_chars():
    raw = "Hello\x00   world!\r\n\r\n\r\n\r\nLine\t2  "
    assert clean_text(raw) == "Hello world!\n\nLine 2"


@pytest.mark.skipif(not SAMPLE_UPLOAD.exists(), reason="sample_data not present")
def test_sample_edge_cases():
    # Latin-1 encoded text file
    latin1 = extract_text(SAMPLE_UPLOAD / "Edge_Cases" / "Cafeteria_Notice_latin1.txt")
    assert "Café Nimbus" in latin1
    assert "crème brûlée" in latin1

    # Empty 0-byte file
    with pytest.raises(EmptyDocumentError):
        extract_text(SAMPLE_UPLOAD / "Edge_Cases" / "Empty_Notes.txt")

    # Unsupported image
    with pytest.raises(UnsupportedFileError):
        extract_text(SAMPLE_UPLOAD / "Edge_Cases" / "Office_Photo.png")

    # Corrupt PDF
    with pytest.raises(DocumentParseError) as exc_corrupt:
        extract_text(SAMPLE_UPLOAD / "Edge_Cases" / "Corrupt_Report.pdf")
    assert exc_corrupt.value.reason == "corrupt_pdf"

    # Password-protected PDF
    with pytest.raises(DocumentParseError) as exc_locked:
        extract_text(SAMPLE_UPLOAD / "Edge_Cases" / "Board_Minutes_Locked.pdf")
    assert exc_locked.value.reason == "password_protected"


@pytest.mark.skipif(not SAMPLE_UPLOAD.exists(), reason="sample_data not present")
def test_scanned_pdf_ocr():
    text = extract_text(SAMPLE_UPLOAD / "Edge_Cases" / "Vendor_Agreement_Scanned.pdf", enable_ocr=True)
    assert "kaveri" in text.lower() or "payment" in text.lower()


@pytest.mark.skipif(not SAMPLE_UPLOAD.exists(), reason="sample_data not present")
def test_docx_and_pdf_extraction():
    leave = extract_text(SAMPLE_UPLOAD / "HR" / "Leave_Policy.docx")
    assert "intern" in leave.lower()

    compliance = extract_text(SAMPLE_UPLOAD / "Policies" / "Compliance_Policy.docx")
    assert "compliance" in compliance.lower()

    refund = extract_text(SAMPLE_UPLOAD / "Policies" / "Refund_Policy.pdf")
    assert "refund" in refund.lower()
