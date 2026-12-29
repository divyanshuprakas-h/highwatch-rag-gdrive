"""End-to-end evaluation against nimbus_sample_data (initial sync + sync_changes)."""
import asyncio
import json
from pathlib import Path
import shutil
import tempfile

from connectors.local_drive import LocalDriveConnector
from embedding.sentence_tf import SentenceTransformersEmbedder
from search.faiss_store import FAISSVectorStore
from search.llm import ExtractiveLLMClient, OllamaLLMClient
from search.rag import RAGService
from search.sync_state import SyncStateStore

SAMPLE_ROOT = Path(__file__).resolve().parent.parent / "sample_data" / "nimbus_sample_data"

QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What does SOP-SEC-014 cover?",
    "What is the annual learning budget?",
    "What are the payment terms with Kaveri Logistics?",
    "When are supplier deliveries?",
    "What is the CEO's salary?",
    "What is our stock option policy?",
]


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        drive_dir = tmp / "drive"
        shutil.copytree(SAMPLE_ROOT / "drive_upload", drive_dir)

        id_overrides = {
            "Policies/Refund_Policy.pdf": "gdrive_refund_001",
            "SOPs/IT_Security_SOP.txt": "gdrive_sop_014",
            "SOPs/SOP-SEC-014.txt": "gdrive_sop_014",
            "HR/Leave_Policy.docx": "gdrive_leave_001",
        }

        connector = LocalDriveConnector(root_dir=drive_dir, id_overrides=id_overrides)
        embedder = SentenceTransformersEmbedder(model_name="all-MiniLM-L6-v2", batch_size=32)
        store = FAISSVectorStore(index_path=tmp / "faiss.index", dimension=embedder.dimension)
        sync_state = SyncStateStore(db_path=tmp / "sync.db")

        # Try Ollama; fall back to extractive if Ollama daemon isn't running
        llm = OllamaLLMClient(model="llama3.2:3b")
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
            if r.status_code != 200:
                llm = ExtractiveLLMClient()
        except Exception:
            llm = ExtractiveLLMClient()

        rag = RAGService(
            connector=connector,
            embedder=embedder,
            vector_store=store,
            sync_state=sync_state,
            llm=llm,
            downloads_dir=tmp / "downloads",
        )

        print("=== INITIAL SYNC ===")
        s1 = await rag.sync_drive()
        print(json.dumps({
            "total_discovered": s1.total_discovered,
            "added": s1.added,
            "skipped": s1.skipped,
            "failed": s1.failed,
            "chunks_indexed": s1.chunks_indexed,
        }, indent=2))

        print("\n=== SAMPLE QUESTIONS (INITIAL) ===")
        for q in QUESTIONS:
            res = await rag.ask(q)
            print(f"\nQ: {q}")
            print(f"A: {res.answer}")
            print(f"Sources: {res.sources}")

        # Apply sync_changes/INSTRUCTIONS.txt
        print("\n=== APPLYING SYNC CHANGES (EDIT, RENAME, DELETE) ===")
        shutil.copy2(SAMPLE_ROOT / "sync_changes" / "Refund_Policy.pdf", drive_dir / "Policies" / "Refund_Policy.pdf")
        (drive_dir / "SOPs" / "IT_Security_SOP.txt").rename(drive_dir / "SOPs" / "SOP-SEC-014.txt")
        (drive_dir / "HR" / "Leave_Policy.docx").unlink()

        s2 = await rag.sync_drive()
        print(json.dumps({
            "updated": s2.updated,
            "renamed": s2.renamed,
            "deleted": s2.deleted,
            "unchanged": s2.unchanged,
            "chunks_indexed": s2.chunks_indexed,
        }, indent=2))

        print("\n=== POST-SYNC VERIFICATION ===")
        for q in [
            "What is our refund policy?",
            "What does SOP-SEC-014 cover?",
            "How many earned leaves does an intern get?",
        ]:
            res = await rag.ask(q)
            print(f"\nQ: {q}")
            print(f"A: {res.answer}")
            print(f"Sources: {res.sources}")


if __name__ == "__main__":
    asyncio.run(main())
