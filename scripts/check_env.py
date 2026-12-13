"""Print the versions that matter for reproducibility and check that Ollama is reachable.

Usage:
    python scripts/check_env.py            # versions + Ollama check
    python scripts/check_env.py --models   # also download/load the embedding and re-rank models once

Paths are printed relative to the project so the output is safe to share.
"""

from __future__ import annotations

import argparse
from importlib import metadata
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pmrag.config import Settings  # noqa: E402

# Distribution names as installed by pip; versions come from package metadata,
# which also works for packages without a __version__ attribute (rank-bm25).
PACKAGES = [
    "torch", "numpy", "transformers", "sentence-transformers", "langchain", "langchain-core",
    "langchain-community", "langchain-ollama", "chromadb", "rank-bm25", "fastapi", "PyYAML", "pytest",
]


def versions() -> bool:
    ok = True
    print(f"{'python':<24}{platform.python_version()} ({platform.machine()}, {platform.system()})")
    for name in PACKAGES:
        try:
            print(f"{name:<24}{metadata.version(name)}")
        except metadata.PackageNotFoundError:  # report every missing package, do not stop at the first
            ok = False
            print(f"{name:<24}MISSING")
    return ok


def ollama(settings: Settings) -> bool:
    url = settings.ollama_host.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            tags = json.load(resp)
    except Exception as exc:
        print(f"{'ollama':<24}UNREACHABLE at {settings.ollama_host} ({exc})")
        return False
    names = {m["name"] for m in tags.get("models", [])}
    ok = True
    for wanted in (settings.gen_model, settings.judge_model):
        present = wanted in names or f"{wanted}:latest" in names
        ok &= present
        print(f"{'ollama ' + wanted:<24}{'present' if present else 'MISSING (ollama pull ' + wanted + ')'}")
    return ok


def models(settings: Settings) -> bool:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    start = time.perf_counter()
    emb = SentenceTransformer(settings.embedding_model)
    dim = len(emb.encode("connection pool exhausted"))
    print(f"{'embedding':<24}{settings.embedding_model} dim={dim} ({time.perf_counter() - start:.1f}s)")
    start = time.perf_counter()
    ce = CrossEncoder(settings.rerank_model)
    score = float(ce.predict([("redis timeout", "Redis connections timed out under load")])[0])
    print(f"{'reranker':<24}{settings.rerank_model} sample_score={score:.2f} ({time.perf_counter() - start:.1f}s)")
    return dim > 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", action="store_true", help="load the embedding and re-rank models")
    args = parser.parse_args()
    settings = Settings.from_env()
    ok = versions()
    ok &= ollama(settings)
    if args.models:
        ok &= models(settings)
    print("\nENVIRONMENT OK" if ok else "\nENVIRONMENT HAS PROBLEMS (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
