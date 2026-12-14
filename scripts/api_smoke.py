"""Smoke test against a running service (local or Docker Compose).

    python scripts/api_smoke.py [--url http://127.0.0.1:8080]

Checks /health and /ready, asks one answerable and one unanswerable golden question,
and prints /metrics. Reads API_KEY from the environment or .env. Exit code 1 on failure.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pmrag.golden import load_questions  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    key = os.environ.get("API_KEY", "")
    if not key:
        print("API_KEY is not set (environment or .env)")
        return 1
    headers = {"X-API-Key": key}
    with httpx.Client(base_url=args.url, timeout=300) as c:
        print("health ", c.get("/health").json())
        ready = c.get("/ready")
        print("ready  ", ready.status_code, ready.json())
        if ready.status_code != 200:
            return 1
        golden = load_questions(ROOT / "eval" / "golden_set.yaml")
        picks = [next(q for q in golden if q.answerable), next(q for q in golden if not q.answerable)]
        for q in picks:
            r = c.post("/ask", json={"question": q.question}, headers=headers)
            if r.status_code != 200:
                print(f"{q.id} HTTP {r.status_code}: {r.text}")
                return 1
            b = r.json()
            print(f"\n{q.id} ({'answerable' if q.answerable else 'unanswerable'}): {q.question}")
            print(f"  refused={b['refused']} citations={b['citations']} top_score={b['top_score']} "
                  f"retrieval={b['retrieval_ms']}ms generation={b['generation_ms'] / 1000:.1f}s")
            print(f"  answer: {b['answer'][:300]}")
        m = c.get("/metrics", headers=headers).json()
        print(f"\nmetrics totals {m['totals']}  alerts firing {m['alerts_firing']}")
        unauth = c.post("/ask", json={"question": "test question"})
        print(f"without key: HTTP {unauth.status_code}")
        return 0 if unauth.status_code == 401 else 1


if __name__ == "__main__":
    sys.exit(main())
