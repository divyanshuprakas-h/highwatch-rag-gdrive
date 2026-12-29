from dataclasses import dataclass, field
import re
from typing import Any


@dataclass(slots=True)
class DocumentChunk:
    """A single text chunk with its retrieval metadata."""

    chunk_id: str
    chunk_text: str
    doc_id: str
    file_name: str
    source: str = "gdrive"
    folder: str = ""
    mime_type: str = ""
    modified_time: str = ""
    content_hash: str = ""
    chunk_index: int = 0
    total_chunks: int = 1
    extra: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "source": self.source,
            "folder": self.folder,
            "mime_type": self.mime_type,
            "modified_time": self.modified_time,
            "content_hash": self.content_hash,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            **self.extra,
        }


def _split_recursive(text: str, chunk_size: int) -> list[str]:
    """Split text into pieces <= chunk_size along paragraph, line, and sentence boundaries."""
    if len(text) <= chunk_size:
        return [text]

    # Try paragraph, then line, then sentence, then word boundaries
    for sep in ("\n\n", "\n", r"(?<=[.!?])\s+", " "):
        if sep.startswith("("):
            parts = re.split(sep, text)
        else:
            parts = text.split(sep)

        if len(parts) == 1:
            continue

        joiner = " " if sep.startswith("(") or sep == " " else sep
        segments: list[str] = []
        current = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            candidate = f"{current}{joiner}{part}" if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    segments.append(current)
                if len(part) > chunk_size:
                    segments.extend(_split_recursive(part, chunk_size))
                    current = ""
                else:
                    current = part
        if current:
            segments.append(current)
        if segments:
            return segments

    # Hard character split fallback
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def chunk_text(
    text: str,
    doc_id: str,
    file_name: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    min_chunk_chars: int = 30,
    source: str = "gdrive",
    folder: str = "",
    mime_type: str = "",
    modified_time: str = "",
    content_hash: str = "",
) -> list[DocumentChunk]:
    """Chunk cleaned text into overlapping segments with full metadata."""
    if not text or not text.strip():
        return []

    raw_segments = _split_recursive(text.strip(), chunk_size=chunk_size)

    # Apply overlap between adjacent segments
    merged: list[str] = []
    for idx, seg in enumerate(raw_segments):
        if idx > 0 and chunk_overlap > 0:
            prev = raw_segments[idx - 1]
            tail = prev[-chunk_overlap:].lstrip()
            # Avoid cutting mid-word at the start of the overlap tail
            space_pos = tail.find(" ")
            if 0 < space_pos < len(tail) // 2:
                tail = tail[space_pos + 1 :]
            combined = f"{tail}\n{seg}".strip() if tail else seg
        else:
            combined = seg

        if len(combined) >= min_chunk_chars or len(raw_segments) == 1:
            merged.append(combined)

    total = len(merged)
    return [
        DocumentChunk(
            chunk_id=f"{doc_id}::chunk_{i}",
            chunk_text=chunk,
            doc_id=doc_id,
            file_name=file_name,
            source=source,
            folder=folder,
            mime_type=mime_type,
            modified_time=modified_time,
            content_hash=content_hash,
            chunk_index=i,
            total_chunks=total,
        )
        for i, chunk in enumerate(merged)
    ]
