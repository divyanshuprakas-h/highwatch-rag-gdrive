import json
import sys
import time
import httpx

BASE = "http://127.0.0.1:8000"


def type_print(text: str, delay: float = 0.025) -> None:
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(delay)
    print()


def main() -> None:
    print("\033[2J\033[H", end="")
    print("\033[1;36m=== Highwatch AI: Google Drive RAG Live Demo ===\033[0m\n")
    time.sleep(1.0)

    type_print("\033[1;33m$ curl -s -X POST http://127.0.0.1:8000/sync-drive\033[0m")
    r = httpx.post(f"{BASE}/sync-drive", json={"force_full": True}, timeout=60.0).json()
    summary = {k: v for k, v in r.items() if k != "details"}
    print(json.dumps(summary, indent=2))
    time.sleep(1.5)

    queries = [
        ("What is our refund policy?", None),
        ("What are the payment terms with Kaveri Logistics?", None),
        ("What is our stock option policy?", None),
    ]

    for q, flt in queries:
        payload = {"query": q}
        if flt:
            payload["filters"] = flt
        print()
        type_print(
            f"\033[1;33m$ curl -s -X POST http://127.0.0.1:8000/ask -d '{json.dumps(payload)}'\033[0m",
            delay=0.02,
        )
        res = httpx.post(f"{BASE}/ask", json=payload, timeout=60.0).json()
        print(
            json.dumps(
                {
                    "answer": res["answer"],
                    "sources": res["sources"],
                    "cached": res["cached"],
                },
                indent=2,
            )
        )
        time.sleep(2.0)

    print("\n\033[1;32mDemo complete.\033[0m")
    time.sleep(2.0)


if __name__ == "__main__":
    main()
