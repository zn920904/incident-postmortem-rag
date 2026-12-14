"""Calibration run of the deployed service: the golden questions through POST /ask.

    python scripts/calibrate_service.py --env docker [--url http://127.0.0.1:8080]

Writes results/service/calibration_<env>.json with one row per question (refused,
citations, top score, retrieval and generation time as the service measured them) and the
served configuration from /metrics. `python -m pmrag.monitor thresholds --from <file>`
turns it into alert thresholds, so the monitor compares the deployment with itself.
No judge is involved: this measures behaviour and latency, not answer quality.
Reads API_KEY from the environment or .env. Takes about 30 x the generation time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pmrag.golden import load_questions  # noqa: E402

FIELDS = ("refused", "citations", "invalid_citations", "context_sections", "top_score", "retrieval_ms",
          "generation_ms")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--env", required=True, help="label for where the service runs, e.g. docker or local")
    args = parser.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass
    headers = {"X-API-Key": os.environ.get("API_KEY", "")}
    questions = load_questions(ROOT / "eval" / "golden_set.yaml")
    rows = []
    with httpx.Client(base_url=args.url, timeout=600) as c:
        if c.get("/ready").status_code != 200:
            print("service is not ready; check GET /ready")
            return 1
        served = c.get("/metrics", headers=headers).raise_for_status().json()["served"]
        print(f"calibrating {args.env}: {served}")
        for i, q in enumerate(questions, start=1):
            r = c.post("/ask", json={"question": q.question}, headers=headers)
            if r.status_code != 200:
                print(f"{q.id}: HTTP {r.status_code} {r.text}")
                return 1
            b = r.json()
            rows.append({"id": q.id, "use_case": q.use_case, "answerable": q.answerable,
                         **{k: b[k] for k in FIELDS}})
            print(f"  [{i}/{len(questions)}] {q.id} refused={b['refused']} retrieval {b['retrieval_ms']:.0f} ms "
                  f"generation {b['generation_ms'] / 1000:.1f} s", flush=True)
    out = ROOT / "results" / "service" / f"calibration_{args.env}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"environment": args.env, "recorded_at": time.strftime("%Y-%m-%d"),
                               **{k: served[k] for k in ("method", "context", "gen_model", "prompt_version",
                                                         "torch_threads")},
                               "questions": rows}, indent=2) + "\n")
    print(f"written to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
