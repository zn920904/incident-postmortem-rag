"""Measure retrieval latency inside the running service via POST /search (no LLM).

    python scripts/latency_probe.py [--url http://127.0.0.1:8080] [--n 20] [--gap 3]

Sends the golden questions back to back, then again with a pause of --gap seconds before
each request, and prints p50 / p95 / max of the server-side retrieval_ms for both.
Reads API_KEY from the environment or .env.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pmrag.golden import load_questions  # noqa: E402


def summary(label: str, ms: list[float]) -> str:
    ordered = sorted(ms)
    p95 = ordered[max(0, int(round(0.95 * len(ordered))) - 1)]
    slow = sum(m > 250 for m in ordered)
    return (f"{label:<22} n={len(ms)}  p50 {statistics.median(ms):7.1f} ms  p95 {p95:7.1f} ms  "
            f"max {ordered[-1]:7.1f} ms  over 250 ms: {slow}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--gap", type=float, default=3.0)
    args = parser.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    headers = {"X-API-Key": os.environ.get("API_KEY", "")}
    questions = [q.question for q in load_questions(ROOT / "eval" / "golden_set.yaml")][: args.n]
    with httpx.Client(base_url=args.url, timeout=60) as c:
        for label, gap in (("back to back", 0.0), (f"{args.gap:g} s gap", args.gap)):
            ms = []
            for q in questions:
                time.sleep(gap)
                r = c.post("/search", json={"question": q}, headers=headers)
                r.raise_for_status()
                ms.append(r.json()["retrieval_ms"])
            print(summary(label, ms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
