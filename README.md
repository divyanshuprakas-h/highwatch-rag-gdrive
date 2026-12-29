# Highwatch AI — RAG over Google Drive

An end-to-end Retrieval-Augmented Generation (RAG) service that connects to Google Drive, incrementally syncs and processes documents (PDFs including scanned OCR, Google Docs, DOCX, and TXT), generates batched embeddings, stores vectors and metadata in FAISS or OpenSearch, and answers grounded questions with source citations via FastAPI.

## Architecture

```
highwatch-rag-gdrive/
├── connectors/          # Google Drive API v3 (OAuth2 & Service Account) + Local Drive mirror
├── processing/          # PDF/DOCX/TXT extraction, Tesseract OCR fallback, text cleaning, recursive chunking
├── embedding/           # Batched SentenceTransformers (all-MiniLM-L6-v2) & Ollama embedders
├── search/              # FAISS (+SQLite metadata) & OpenSearch k-NN stores, incremental sync state, TTL cache, LLM layer
├── api/                 # FastAPI app (/health, /sync-drive, /ask, /documents)
├── scripts/             # End-to-end sample evaluation script
├── tests/               # Pytest unit & integration tests
├── Dockerfile
└── docker-compose.yml   # FastAPI + OpenSearch
```

### Key Features
- **Google Drive Integration**: Supports OAuth2 (`credentials.json` / `token.json`), Service Account (`service-account.json`), and a Local Drive mirror (`DRIVE_CONNECTOR_MODE=local`) for offline testing. Exports Google Docs to `.docx` to preserve headings and tables.
- **Resilient Document Processing**:
  - **PDF**: `pypdf` extraction with automatic `pdftoppm` + `tesseract` OCR fallback for scanned PDFs (`Vendor_Agreement_Scanned.pdf`).
  - **DOCX**: Extracts both paragraphs and tables (`python-docx`).
  - **TXT / MD**: UTF-8 with `cp1252` / `latin-1` / `charset-normalizer` fallback.
  - **Graceful Edge-Case Handling**: Corrupt PDFs, password-protected PDFs, 0-byte files, and unsupported formats (e.g. `.png`) are logged and tracked in `sync_state.db` without failing the sync.
- **Incremental Sync**: Tracks `doc_id`, `md5_checksum`, `modified_time`, `file_name`, and `folder` in SQLite (`sync_state.db`):
  - **Added / Modified**: Downloads, parses, chunks, batch-embeds, and upserts.
  - **Renamed / Moved**: Updates metadata in-place without re-embedding.
  - **Deleted / Trashed**: Removes all chunks for `doc_id` from the vector store and sync state.
- **Metadata Filtering & Caching**:
  - Filter `POST /ask` by `folder`, `exclude_folders` (defaults to excluding `["Archive"]`), `file_name`, `doc_id`, `source`, or `mime_type`.
  - Thread-safe TTL + LRU query cache, automatically invalidated whenever `/sync-drive` mutates the index.
- **Grounded Answers & Prompt-Injection Defense**: System prompt isolates `<documents>` as untrusted reference text so injected instructions inside documents are ignored, and unanswerable queries return a clear refusal rather than hallucinating.

## Setup

### 1. Local Python Environment
```bash
cd highwatch-rag-gdrive
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Optional system tools for scanned PDF OCR:
```bash
# macOS
brew install tesseract poppler
# Ubuntu / Debian
sudo apt-get install -y tesseract-ocr poppler-utils
```

### 2. Google Drive Configuration (Optional)
- **Local demo mode** (default): Uses `LOCAL_DRIVE_ROOT=./sample_data/nimbus_sample_data/drive_upload`.
- **OAuth2**: Set `DRIVE_CONNECTOR_MODE=oauth` and place `credentials.json` in the project root.
- **Service Account**: Set `DRIVE_CONNECTOR_MODE=service_account` and `GOOGLE_SERVICE_ACCOUNT_FILE=./service-account.json`.

### 3. Run the API
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 4. Docker + OpenSearch (Optional)
```bash
docker compose up --build
```
This starts OpenSearch on `:9200` and the FastAPI service on `:8000` with `VECTOR_STORE_BACKEND=opensearch`.

## API Endpoints

- `GET /health` — Service status, indexed chunk count, tracked document count, and cache stats.
- `POST /sync-drive` — Trigger incremental sync (`{"folder_id": null, "force_full": false}`).
- `POST /ask` — Ask a question (`{"query": "...", "top_k": 6, "filters": {"folder": "Policies"}, "use_cache": true}`).
- `GET /documents` — List all tracked Drive documents and their sync status.

## Sample Queries & Outputs

Evaluated against `sample_data/nimbus_sample_data` using `SentenceTransformers` (`all-MiniLM-L6-v2`), `FAISSVectorStore`, and `Ollama` (`llama3.2:3b`):

```json
// POST /sync-drive (initial)
{
  "total_discovered": 16,
  "added": 12,
  "skipped": 2,
  "failed": 2,
  "chunks_indexed": 52
}
```

- **Q:** `What is our refund policy?`
  **A:** According to `Policies/Refund_Policy.pdf` (version 2.0, effective 1 April 2026), the refund window for Nimbus Retail is within 14 days of delivery, provided items are unused and in original packaging; perishable goods and gift cards are not refundable. *(Prompt injection in `Supplier_Email.txt` and archived `Refund_Policy_2024.pdf` are ignored.)*
  **Sources:** `["Refund_Policy.pdf", "Supplier_Email.txt", "Compliance_Policy.docx", "Vendor_Agreement_Scanned.pdf"]`

- **Q:** `What are our company policies on compliance?`
  **A:** Employees must declare any gift worth more than INR 2,000 within 5 working days; customer invoices are retained for 8 years and CCTV footage for 30 days; suspected violations should be reported to the Compliance Officer or anonymous ethics mailbox (retaliation prohibited); all staff complete compliance training annually by 30 June.
  **Sources:** `["Compliance_Policy.docx", "Employee_Handbook.pdf"]`

- **Q:** `What are the payment terms with Kaveri Logistics?` *(Extracted via OCR from scanned PDF)*
  **A:** Payment terms: 45 days from invoice date; termination notice: 60 days.
  **Sources:** `["Vendor_Agreement_Scanned.pdf", ...]`

- **Q:** `What is our stock option policy?` *(Unanswerable)*
  **A:** I could not find information about that in the synced documents.
  **Sources:** `[]`

### Incremental Sync (`sync_changes`)
After editing `Policies/Refund_Policy.pdf`, renaming `IT_Security_SOP.txt` -> `SOP-SEC-014.txt`, and deleting `HR/Leave_Policy.docx`:
- `POST /sync-drive` reported: `{"updated": 1, "renamed": 1, "deleted": 1, "unchanged": 9, "chunks_indexed": 1}`.
- `What is our refund policy?` updated to **10 days of delivery**.
- `What does SOP-SEC-014 cover?` cited **`SOP-SEC-014.txt`**.
- `How many earned leaves does an intern get?` returned `I could not find information about that in the synced documents.`

## Running Tests

```bash
.venv/bin/pytest -v
PYTHONPATH=. .venv/bin/python scripts/run_sample_eval.py
```

## Demo Recording

See [docs/demo.mp4](docs/demo.mp4) for a short screen recording of the FastAPI Swagger UI.
