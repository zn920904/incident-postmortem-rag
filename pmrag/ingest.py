"""Incremental ingestion: bring the index in line with a set of post-mortem files without
rebuilding it.

Each indexed incident has an entry in a small registry collection next to the chunk
collection ("<collection>-docs"): its full Markdown text, the SHA-256 of that text and the
file it came from. Ingestion compares the files with the registry and sorts every incident
into one of four groups:

    added      in the files, not in the index      -> chunk, embed and add
    changed    in both, text differs                -> delete its chunks, add the new ones
    unchanged  in both, same text                   -> nothing
    missing    in the index, not in the files       -> kept and reported; removed with --prune

Chunk IDs are derived from the section and chunk position, and an incident's chunks are
always deleted before its chunks are added, so running the same ingestion twice changes
nothing and a changed incident never leaves stale chunks behind. The registry entry is
written last: if a run stops half way, the next run sees the incident as added or changed
and redoes it.

The served pipeline reads incidents and BM25 chunks back from the index (load_indexed), so
an ingested incident is answerable, filterable and keyword-searchable after the service
restarts, without rebuilding its image.

The frozen evaluation sets are labelled against the 30 incidents in data/postmortems,
fingerprinted in eval/corpus.json. Evaluations and regression gates refuse an index that
holds anything else (frozen_corpus_problem), so an ingested incident can never shift a
committed number unnoticed.

    python -m pmrag.ingest                                   # data/postmortems
    python -m pmrag.ingest data/postmortems examples/new_postmortems
    python -m pmrag.ingest --prune                           # also remove incidents not in the files
    python -m pmrag.ingest --dry-run ...                     # report the plan, change nothing
    python -m pmrag.ingest verify                            # incremental == full rebuild, real models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from pmrag.config import PROJECT_ROOT, Settings  # noqa: E402
from pmrag.corpus import CROSS_REFERENCE, SECTION_ORDER, CorpusError, PostMortem, parse_document  # noqa: E402

REGISTRY_SUFFIX = "-docs"
CORPUS_FILE = PROJECT_ROOT / "eval" / "corpus.json"


class IngestError(RuntimeError):
    """The index cannot be updated safely (wrong embedding model, invalid files)."""


@dataclass(frozen=True)
class Source:
    doc: PostMortem
    text: str
    sha256: str

    @property
    def doc_id(self) -> str:
        return self.doc.id


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def corpus_fingerprint(shas: dict[str, str]) -> str:
    """One hash for a set of incidents: their ids and text hashes, in id order."""
    lines = "".join(f"{doc_id} {sha}\n" for doc_id, sha in sorted(shas.items()))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- files

def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name  # never record an absolute path


def _files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            found = sorted(p.glob("PM-*.md"))
            if not found:
                raise IngestError(f"no PM-*.md files in {p.name}/")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            raise IngestError(f"{p.name}: no such file or directory")
    return files


def load_sources(paths: list[Path], root: Path = PROJECT_ROOT, known_ids: set[str] = frozenset()) -> list[Source]:
    """Parse and validate every PM-*.md file under the given files and directories.

    known_ids are incidents already in the index: a new post-mortem may reference them."""
    sources: list[Source] = []
    errors: list[str] = []
    seen: dict[str, str] = {}
    for path in _files(paths):
        rel = _relative(path, root)
        text = path.read_text(encoding="utf-8")
        try:
            doc = parse_document(text, rel)
        except CorpusError as exc:
            errors.append(str(exc))
            continue
        if doc.id in seen:
            errors.append(f"{rel}: {doc.id} is also defined in {seen[doc.id]}")
            continue
        seen[doc.id] = rel
        sources.append(Source(doc, text, sha256(text)))
    known = set(seen) | set(known_ids)
    for s in sources:
        for sec in s.doc.sections.values():
            for ref in sorted(set(CROSS_REFERENCE.findall(sec.text)) - known):
                errors.append(f"{s.doc.path}: section {sec.slug} references unknown {ref}")
    if errors:
        raise IngestError("\n".join(errors))
    return sorted(sources, key=lambda s: s.doc_id)


# ---------------------------------------------------------------- registry

def registry_name(settings: Settings) -> str:
    return settings.collection + REGISTRY_SUFFIX


def open_registry(client, settings: Settings, create: bool = True):
    """The registry holds one record per incident; its vectors are placeholders, never searched."""
    name = registry_name(settings)
    if create:
        return client.get_or_create_collection(name, metadata={"hnsw:space": "l2"}, embedding_function=None)
    try:
        return client.get_collection(name, embedding_function=None)
    except Exception:  # missing collection; the exception type differs between Chroma versions
        return None


def registry_entries(registry) -> dict[str, dict]:
    """doc_id -> {"sha256", "source", "text"} for every indexed incident."""
    got = registry.get(include=["documents", "metadatas"])
    return {i: {**m, "text": t} for i, t, m in zip(got["ids"], got["documents"], got["metadatas"])}


def chunk_doc_ids(store) -> set[str]:
    got = store._collection.get(include=["metadatas"])
    return {m["doc_id"] for m in got["metadatas"]}


# ---------------------------------------------------------------- plan and apply

@dataclass
class Plan:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"added": self.added, "changed": self.changed, "unchanged": self.unchanged, "missing": self.missing}


def make_plan(sources: list[Source], indexed: dict[str, dict]) -> Plan:
    plan = Plan()
    for s in sources:
        entry = indexed.get(s.doc_id)
        if entry is None:
            plan.added.append(s.doc_id)
        elif entry["sha256"] != s.sha256:
            plan.changed.append(s.doc_id)
        else:
            plan.unchanged.append(s.doc_id)
    files = {s.doc_id for s in sources}
    plan.missing = sorted(set(indexed) - files)
    return plan


@dataclass
class Report:
    plan: Plan
    pruned: list[str]
    chunks_added: int
    chunks_deleted: int
    vectors: int
    fingerprint: str
    seconds: float
    dry_run: bool = False
    prune: bool = False


def _delete_doc(store, doc_id: str) -> int:
    existing = store._collection.get(where={"doc_id": doc_id}, include=[])["ids"]
    if existing:
        store._collection.delete(ids=existing)
    return len(existing)


def apply_sources(sources: list[Source], settings: Settings, embeddings, client,
                  prune: bool = False, dry_run: bool = False) -> Report:
    """Bring the chunk collection and registry in line with sources (see module docstring)."""
    from pmrag.chunking import ChunkConfig, chunk_document
    from pmrag.index import add_chunks, embedding_mismatch, open_store

    start = time.perf_counter()
    store = open_store(settings, embeddings, client)
    problem = embedding_mismatch(store, settings)
    if problem:
        raise IngestError(f"refusing to add vectors: {problem}")
    registry = open_registry(client, settings, create=not dry_run)
    indexed = registry_entries(registry) if registry is not None else {}
    plan = make_plan(sources, indexed)
    by_id = {s.doc_id: s for s in sources}
    pruned: list[str] = []
    added = deleted = 0
    if not dry_run:
        for doc_id in plan.added + plan.changed:
            src = by_id[doc_id]
            deleted += _delete_doc(store, doc_id)
            chunks = chunk_document(src.doc, ChunkConfig())
            add_chunks(store, chunks)
            added += len(chunks)
            registry.upsert(ids=[doc_id], documents=[src.text], embeddings=[[1.0]],
                            metadatas=[{"sha256": src.sha256, "source": src.doc.path}])
        if prune:
            for doc_id in plan.missing:
                deleted += _delete_doc(store, doc_id)
                registry.delete(ids=[doc_id])
                pruned.append(doc_id)
    final = {s.doc_id: s.sha256 for s in sources}
    if not prune:
        final.update({d: indexed[d]["sha256"] for d in plan.missing})
    return Report(plan, pruned, added, deleted, store._collection.count(), corpus_fingerprint(final),
                  time.perf_counter() - start, dry_run, prune)


def ingest(paths: list[Path], settings: Settings, embeddings, client, prune: bool = False,
           dry_run: bool = False, root: Path = PROJECT_ROOT) -> Report:
    registry = open_registry(client, settings, create=False)
    known = set(registry_entries(registry)) if registry is not None and not prune else set()
    return apply_sources(load_sources(paths, root, known), settings, embeddings, client, prune, dry_run)


def drop(client, settings: Settings) -> None:
    for name in (settings.collection, registry_name(settings)):
        try:
            client.delete_collection(name)
        except Exception:  # does not exist yet
            pass


def rebuild(paths: list[Path], settings: Settings, embeddings, client, root: Path = PROJECT_ROOT) -> Report:
    """Full rebuild: drop the chunk collection and the registry, then ingest everything."""
    sources = load_sources(paths, root)
    drop(client, settings)
    return apply_sources(sources, settings, embeddings, client)


# ---------------------------------------------------------------- reading the index back

def _chunk_order(meta: dict) -> tuple:
    # The order chunk_corpus produces: incident id, section order, chunk position. BM25 breaks
    # score ties by position, so the served order must not depend on how Chroma returns rows.
    return meta["doc_id"], SECTION_ORDER.index(meta["section"]), int(meta["chunk_index"])


def load_indexed(store, client, settings: Settings):
    """Incidents (from the registry) and chunks (from the chunk collection) as the service
    uses them. Returns (docs sorted by id, IndexedChunk list in corpus order)."""
    from pmrag.retrieval import IndexedChunk

    registry = open_registry(client, settings, create=False)
    if registry is None:
        raise IngestError("the index has no document registry; rebuild it (make index)")
    entries = registry_entries(registry)
    docs = [parse_document(entries[d]["text"], entries[d]["source"]) for d in sorted(entries)]
    got = store._collection.get(include=["documents", "metadatas"])
    rows = sorted(zip(got["metadatas"], got["documents"]), key=lambda r: _chunk_order(r[0]))
    chunks = [IndexedChunk(m["chunk_id"], m["section_id"], m["doc_id"], text) for m, text in rows]
    return docs, chunks


def consistency_problem(store, client, settings: Settings) -> str | None:
    """Why the chunk collection and the registry disagree about which incidents exist, or None."""
    registry = open_registry(client, settings, create=False)
    if registry is None:
        return "the index has no document registry; rebuild it (make index)"
    registered = set(registry_entries(registry))
    chunked = chunk_doc_ids(store)
    if registered != chunked:
        only_reg = sorted(registered - chunked)
        only_chunks = sorted(chunked - registered)
        return (f"registry and chunks disagree (registry only: {only_reg}, chunks only: {only_chunks}); "
                "run the ingestion again")
    return None


# ---------------------------------------------------------------- frozen corpus

def frozen_corpus(path: Path = CORPUS_FILE) -> dict:
    return json.loads(path.read_text())


def write_frozen_corpus(data_dir: Path, path: Path = CORPUS_FILE) -> dict:
    shas = {s.doc_id: s.sha256 for s in load_sources([data_dir])}
    record = {"documents": len(shas), "fingerprint": corpus_fingerprint(shas), "sha256": shas}
    path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def frozen_corpus_problem(store, client, settings: Settings, path: Path = CORPUS_FILE) -> str | None:
    """Why this index is not the frozen evaluation corpus, or None. Evaluations and gates
    refuse anything else: the labels and baselines were made for exactly these incidents."""
    registry = open_registry(client, settings, create=False)
    if registry is None:
        return "the index has no document registry; rebuild it with `make index`"
    shas = {d: e["sha256"] for d, e in registry_entries(registry).items()}
    frozen = frozen_corpus(path)
    if corpus_fingerprint(shas) == frozen["fingerprint"]:
        return consistency_problem(store, client, settings)
    expected = frozen["sha256"]
    extra = sorted(set(shas) - set(expected))
    gone = sorted(set(expected) - set(shas))
    edited = sorted(d for d in set(shas) & set(expected) if shas[d] != expected[d])
    parts = [f"{name}: {ids}" for name, ids in (("extra", extra), ("missing", gone), ("edited", edited)) if ids]
    return ("the index is not the frozen evaluation corpus (" + "; ".join(parts) + "); "
            "rebuild it with `make index` or remove ingested incidents with `make ingest-prune`")


# ---------------------------------------------------------------- CLI

def print_report(r: Report) -> None:
    p = r.plan
    print(f"added       {len(p.added):>3}  {' '.join(p.added)}")
    print(f"changed     {len(p.changed):>3}  {' '.join(p.changed)}")
    print(f"unchanged   {len(p.unchanged):>3}")
    if p.missing:
        if r.prune:
            state = "would be removed (--prune)" if r.dry_run else "removed (--prune)"
        else:
            state = "kept; not in the files (use --prune to remove)"
        print(f"missing     {len(p.missing):>3}  {' '.join(p.missing)}  -> {state}")
    else:
        print("missing       0")
    if r.dry_run:
        print("dry run: nothing written")
    else:
        print(f"chunks      +{r.chunks_added} / -{r.chunks_deleted}, {r.vectors} vectors in the index")
    frozen = frozen_corpus()["fingerprint"]
    match = "yes" if r.fingerprint == frozen else "no (evaluations and gates will refuse this index)"
    print(f"frozen evaluation corpus: {match}{' (after these changes)' if r.dry_run else ''}")
    print(f"took        {r.seconds:.1f}s")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["verify"]:
        from pmrag.ingest_verify import main as verify_main

        return verify_main(argv[1:])
    parser = argparse.ArgumentParser(prog="python -m pmrag.ingest", description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", type=Path, help="files or directories (default: DATA_DIR)")
    parser.add_argument("--prune", action="store_true", help="remove indexed incidents that are not in the files")
    parser.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    args = parser.parse_args(argv)

    from pmrag.index import make_client, make_embeddings

    settings = Settings.from_env()
    paths = args.paths or [settings.data_dir]
    try:
        report = ingest(paths, settings, make_embeddings(settings), make_client(settings),
                        prune=args.prune, dry_run=args.dry_run)
    except IngestError as exc:
        print(f"Ingestion refused:\n{exc}")
        return 1
    where = f"{settings.chroma_host}:{settings.chroma_port}" if settings.chroma_host else "chroma_db/"
    print(f"index       collection '{settings.collection}' at {where}")
    print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
