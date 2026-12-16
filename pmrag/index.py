"""Build and open the Chroma vector index.

Nothing here runs at import time: models and database connections are created by the
functions below, so tests and the API decide when to pay that cost.

    python -m pmrag.index        # rebuild the local index from data/postmortems

Adding or updating incidents without a rebuild: pmrag.ingest.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # must be set before chromadb is imported

import chromadb  # noqa: E402
from langchain_community.vectorstores import Chroma  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

from pmrag.chunking import Chunk, ChunkConfig, chunk_corpus  # noqa: E402
from pmrag.config import PROJECT_ROOT, Settings  # noqa: E402
from pmrag.corpus import load_corpus  # noqa: E402

# LangChain 0.3 marks these community wrappers as deprecated in favour of separate
# packages; the pinned versions work, so keep the output readable.
warnings.filterwarnings("ignore", message=r".*was deprecated in LangChain.*")

# Chroma's HNSW defaults (search_ef=10) make dense search approximate: on a test with 300
# clustered vectors a third of the queries missed true top-20 neighbours, and the graph
# built by multi-threaded inserts can differ between builds, so results drift with every
# rebuild. The corpus has a few hundred chunks, so a large ef costs nothing and makes the
# search exact; pmrag.gates checks this against brute-force cosine on every CI run.
COLLECTION_METADATA = {"hnsw:space": "cosine", "hnsw:search_ef": 200, "hnsw:construction_ef": 200}
BATCH_SIZE = 64


def configure_torch(settings: Settings) -> int:
    """Apply TORCH_THREADS process-wide (embedding and cross-encoder models); returns it."""
    import torch

    torch.set_num_threads(settings.torch_threads)
    return torch.get_num_threads()


def make_embeddings(settings: Settings) -> Embeddings:
    """Sentence-transformers model, normalised so cosine similarity is a dot product."""
    from langchain_community.embeddings import HuggingFaceEmbeddings

    configure_torch(settings)

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def make_client(settings: Settings) -> chromadb.ClientAPI:
    """A Chroma server when CHROMA_HOST is set (Docker Compose), otherwise a local folder."""
    if settings.chroma_host:
        return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def collection_metadata(settings: Settings) -> dict:
    """Search settings plus the embedding model the vectors were made with. Chroma keeps the
    metadata a collection was created with, so the model name stays the one that built it."""
    return {**COLLECTION_METADATA, "embedding_model": settings.embedding_model}


def open_store(settings: Settings, embeddings: Embeddings, client: chromadb.ClientAPI | None = None) -> Chroma:
    return Chroma(
        client=client or make_client(settings),
        collection_name=settings.collection,
        embedding_function=embeddings,
        collection_metadata=collection_metadata(settings),
    )


def embedding_mismatch(store: Chroma, settings: Settings) -> str | None:
    """Why this index must not be queried with this service's embedding model, or None.

    Vectors from another model with the same dimension raise no error: every query returns
    unrelated chunks with low scores and the service still answers. Fault injection showed
    exactly that failure staying silent, caught only by the low-score alert after ten requests."""
    built_with = (store._collection.metadata or {}).get("embedding_model")
    if built_with is None:
        return "the index records no embedding model; rebuild it (make index) to record one"
    if built_with != settings.embedding_model:
        return f"the index was built with {built_with!r} but the service embeds queries with {settings.embedding_model!r}"
    return None


def add_chunks(store: Chroma, chunks: list[Chunk]) -> None:
    """Embed and add chunks under their stable IDs, in batches."""
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        store.add_texts(
            texts=[c.text for c in batch],
            metadatas=[c.metadata for c in batch],
            ids=[c.chunk_id for c in batch],
        )


def build_index(chunks: list[Chunk], settings: Settings, embeddings: Embeddings,
                client: chromadb.ClientAPI | None = None) -> Chroma:
    """Drop and recreate the chunk collection only (no document registry). Tests use it for
    stores that the service never opens; `make index` goes through pmrag.ingest.rebuild."""
    client = client or make_client(settings)
    try:
        client.delete_collection(settings.collection)
    except Exception:  # collection does not exist yet; the error type differs by version
        pass
    store = open_store(settings, embeddings, client)
    add_chunks(store, chunks)
    return store


def main() -> int:
    from pmrag.ingest import frozen_corpus, rebuild

    settings = Settings.from_env()
    docs = load_corpus(settings.data_dir, PROJECT_ROOT)
    config = ChunkConfig()
    chunks = chunk_corpus(docs, config)
    report = rebuild([settings.data_dir], settings, make_embeddings(settings), make_client(settings))
    where = f"{settings.chroma_host}:{settings.chroma_port}" if settings.chroma_host else "chroma_db/"
    frozen = "yes" if report.fingerprint == frozen_corpus()["fingerprint"] else "no"
    print(f"documents   {len(docs)}")
    print(f"chunks      {len(chunks)} (chunk_size={config.chunk_size}, overlap={config.chunk_overlap})")
    print(f"indexed     {report.vectors} vectors in collection '{settings.collection}' at {where}")
    print(f"model       {settings.embedding_model}")
    print(f"frozen evaluation corpus: {frozen}")
    print(f"took        {report.seconds:.1f}s")
    return 0 if report.vectors == len(chunks) else 1


if __name__ == "__main__":
    sys.exit(main())
