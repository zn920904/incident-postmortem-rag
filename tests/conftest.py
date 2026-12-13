"""Shared test fixtures.

Retrieval tests use a deterministic bag-of-words embedding instead of a downloaded
model, so they test the plumbing (chunking, indexing, ranking, scoring) quickly and
without network access. Retrieval quality is measured by the evaluation command, not
by unit tests.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import uuid

import pytest

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_core.embeddings import Embeddings  # noqa: E402

from pmrag.config import PROJECT_ROOT, Settings  # noqa: E402
from pmrag.corpus import load_corpus  # noqa: E402

DIM = 4096
WORD_PATTERN = re.compile(r"[a-z0-9_.]+")


class HashingEmbeddings(Embeddings):
    """Each token increments one of DIM buckets chosen by its hash; vectors are L2-normalised."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for tok in WORD_PATTERN.findall(text.lower()):
            vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture(scope="session")
def docs():
    return load_corpus(Settings.from_env({}).data_dir, PROJECT_ROOT)


@pytest.fixture(scope="session")
def hashing_store(docs):
    """In-memory Chroma collection holding the whole corpus, embedded with HashingEmbeddings."""
    import chromadb

    from pmrag.chunking import chunk_corpus
    from pmrag.index import build_index

    settings = Settings.from_env({"CHROMA_COLLECTION": f"test-{uuid.uuid4().hex[:8]}"})
    client = chromadb.EphemeralClient()
    return build_index(chunk_corpus(docs), settings, HashingEmbeddings(), client=client)
