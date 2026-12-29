from processing.chunker import chunk_text


def test_chunk_text_attaches_metadata_and_overlaps():
    paragraphs = [f"Paragraph {i}. " + ("word " * 40) for i in range(6)]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(
        text=text,
        doc_id="doc_123",
        file_name="Refund_Policy.pdf",
        chunk_size=350,
        chunk_overlap=60,
        source="gdrive",
        folder="Policies",
        mime_type="application/pdf",
        modified_time="2026-12-28T00:00:00Z",
        content_hash="abc123",
    )

    assert len(chunks) > 2
    for idx, ch in enumerate(chunks):
        meta = ch.to_metadata()
        assert meta["doc_id"] == "doc_123"
        assert meta["file_name"] == "Refund_Policy.pdf"
        assert meta["source"] == "gdrive"
        assert meta["folder"] == "Policies"
        assert meta["chunk_index"] == idx
        assert meta["total_chunks"] == len(chunks)
        assert ch.chunk_id == f"doc_123::chunk_{idx}"
