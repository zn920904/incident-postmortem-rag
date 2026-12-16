"""Incremental ingestion: plan, idempotence, edits, pruning, the registry and the frozen-corpus
guard. Uses the hashing embedding and in-memory Chroma, so it tests the bookkeeping, not
retrieval quality; `python -m pmrag.ingest verify` repeats the equivalence check with the
real models."""

from __future__ import annotations

import dataclasses
import shutil
import uuid
from pathlib import Path

import chromadb
import pytest

from pmrag.chunking import ChunkConfig, chunk_corpus, chunk_document
from pmrag.config import PROJECT_ROOT, Settings
from pmrag.corpus import load_corpus
from pmrag.index import open_store
from pmrag.ingest import (
    IngestError,
    consistency_problem,
    corpus_fingerprint,
    frozen_corpus,
    frozen_corpus_problem,
    ingest,
    load_indexed,
    load_sources,
    make_plan,
    rebuild,
)
from tests.conftest import HashingEmbeddings

DATA = Settings.from_env({}).data_dir
EXAMPLES = PROJECT_ROOT / "examples" / "new_postmortems"


@pytest.fixture
def env():
    """A fresh, uniquely named collection pair in the in-memory Chroma."""
    settings = Settings.from_env({"CHROMA_COLLECTION": f"ingest-{uuid.uuid4().hex[:8]}"})
    return settings, HashingEmbeddings(), chromadb.EphemeralClient()


def _store(env):
    settings, emb, client = env
    return open_store(settings, emb, client)


def _ids(store, doc_id=None):
    where = {"doc_id": doc_id} if doc_id else None
    return sorted(store._collection.get(where=where, include=[])["ids"])


def _copy_with(tmp_path: Path, doc_id: str, old: str, new: str) -> Path:
    folder = tmp_path / "copy"
    shutil.copytree(DATA, folder)
    path = folder / f"{doc_id}.md"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    return folder


class TieFreeEmbeddings(HashingEmbeddings):
    """The hashing embedding gives different chunks exactly equal scores, and Chroma orders
    exact ties arbitrarily, so two identical indexes could rank them differently. A small
    text-seeded component makes every score distinct, as with a real sentence embedding."""

    def _embed(self, text: str) -> list[float]:
        import hashlib
        import math
        import random

        rng = random.Random(hashlib.md5(text.encode()).hexdigest())
        vec = [v + 0.01 * rng.random() for v in super()._embed(text)]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


def test_incremental_ingestion_equals_a_full_rebuild():
    """The same sequence `python -m pmrag.ingest verify` runs, with stand-in models."""
    from pmrag.golden import load_questions
    from pmrag.ingest_verify import verify

    def overlap(pairs):  # stand-in cross-encoder: word overlap, deterministic
        return [len(set(q.lower().split()) & set(t.lower().split())) + len(t) * 1e-6 for q, t in pairs]

    questions = load_questions(PROJECT_ROOT / "eval" / "golden_set.yaml")
    result = verify(Settings.from_env({}), TieFreeEmbeddings(), overlap, questions)
    failed = [s for s in result["steps"] if not s["ok"]]
    assert not failed, failed
    assert result["index"]["same_chunk_ids"] and result["index"]["same_registry"]
    assert result["index"]["frozen_fingerprint"]
    assert all(not r["different_rankings"] for r in result["retrieval"].values()), result["retrieval"]
    assert result["ok"]


def test_index_reads_back_exactly_what_the_files_hold(env, docs):
    settings, emb, client = env
    rebuild([DATA], settings, emb, client)
    indexed_docs, chunks = load_indexed(_store(env), client, settings)
    assert indexed_docs == docs  # parsed from the registry: same sections, metadata and paths
    expected = chunk_corpus(docs)
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in expected]  # corpus order, not Chroma's
    assert [c.text for c in chunks] == [c.text for c in expected]


def test_running_twice_changes_nothing(env):
    settings, emb, client = env
    first = ingest([DATA], settings, emb, client)
    again = ingest([DATA], settings, emb, client)
    assert len(first.plan.added) == 30
    assert len(again.plan.unchanged) == 30 and again.chunks_added == again.chunks_deleted == 0
    assert again.vectors == first.vectors == len(chunk_corpus(load_corpus(DATA, PROJECT_ROOT)))


def test_an_edited_incident_leaves_no_stale_chunks(env, tmp_path):
    settings, emb, client = env
    ingest([DATA], settings, emb, client)
    before = _ids(_store(env), "PM-002")
    # Shorten the root cause to one chunk: its later chunk IDs must disappear.
    text = (DATA / "PM-002.md").read_text(encoding="utf-8")
    root_cause = text.split("## Root Cause\n")[1].split("\n## ")[0]
    short = ("An abandoned logical replication slot kept every WAL segment, and nothing capped "
             "the retention, so the orders database disk filled up.")
    folder = _copy_with(tmp_path, "PM-002", root_cause, short)
    report = ingest([folder], settings, emb, client)
    assert report.plan.changed == ["PM-002"] and len(report.plan.unchanged) == 29
    after = _ids(_store(env), "PM-002")
    expected = sorted(c.chunk_id for c in chunk_document(load_sources([folder / "PM-002.md"])[0].doc, ChunkConfig()))
    assert after == expected and len(after) < len(before)
    hits = _store(env)._collection.get(ids=["PM-002#root-cause/0"])["documents"]
    assert short in hits[0]


def test_missing_incidents_are_kept_unless_pruned(env):
    settings, emb, client = env
    ingest([DATA, EXAMPLES], settings, emb, client)
    kept = ingest([DATA], settings, emb, client)
    assert kept.plan.missing == ["PM-031", "PM-032"] and kept.pruned == []
    assert _ids(_store(env), "PM-031")
    pruned = ingest([DATA], settings, emb, client, prune=True)
    assert pruned.pruned == ["PM-031", "PM-032"]
    assert not _ids(_store(env), "PM-031")
    docs, _ = load_indexed(_store(env), client, settings)
    assert len(docs) == 30


def test_dry_run_writes_nothing(env):
    settings, emb, client = env
    ingest([DATA], settings, emb, client)
    report = ingest([DATA, EXAMPLES], settings, emb, client, dry_run=True)
    assert report.plan.added == ["PM-031", "PM-032"] and report.chunks_added == 0
    assert not _ids(_store(env), "PM-031")


def test_ingested_incidents_are_served_and_filterable(env):
    from pmrag.filters import catalog

    settings, emb, client = env
    ingest([DATA, EXAMPLES], settings, emb, client)
    docs, chunks = load_indexed(_store(env), client, settings)
    by_id = {d.id: d for d in docs}
    assert "image-resizer" in catalog(by_id)["services"]
    assert by_id["PM-031"].path == "examples/new_postmortems/PM-031.md"
    assert any(c.doc_id == "PM-032" for c in chunks)


def test_refuses_an_index_built_with_another_embedding_model(env):
    settings, emb, client = env
    ingest([DATA], settings, emb, client)
    other = dataclasses.replace(settings, embedding_model="paraphrase-MiniLM-L3-v2")
    with pytest.raises(IngestError, match="refusing to add vectors"):
        ingest([EXAMPLES], other, emb, client)


def test_new_incidents_may_reference_indexed_ones_but_not_unknown_ones(env, tmp_path):
    settings, emb, client = env
    ingest([DATA], settings, emb, client)
    folder = tmp_path / "new"
    folder.mkdir()
    text = (EXAMPLES / "PM-031.md").read_text(encoding="utf-8")
    (folder / "PM-031.md").write_text(text.replace("## Lessons Learned\n", "## Lessons Learned\nSee PM-002. "),
                                      encoding="utf-8")
    assert ingest([folder], settings, emb, client).plan.added == ["PM-031"]
    (folder / "PM-031.md").write_text(text.replace("## Lessons Learned\n", "## Lessons Learned\nSee PM-099. "),
                                      encoding="utf-8")
    with pytest.raises(IngestError, match="unknown PM-099"):
        ingest([folder], settings, emb, client)


def test_the_same_incident_twice_is_rejected(tmp_path):
    folder = tmp_path / "dup"
    folder.mkdir()
    shutil.copy(DATA / "PM-001.md", folder / "PM-001.md")
    with pytest.raises(IngestError, match="PM-001 is also defined"):
        load_sources([DATA, folder])


def test_plan_sorts_incidents_into_four_groups():
    sources = load_sources([DATA])[:3]
    indexed = {sources[0].doc_id: {"sha256": sources[0].sha256},
               sources[1].doc_id: {"sha256": "old"},
               "PM-099": {"sha256": "x"}}
    plan = make_plan(sources, indexed)
    assert plan.unchanged == [sources[0].doc_id]
    assert plan.changed == [sources[1].doc_id]
    assert plan.added == [sources[2].doc_id]
    assert plan.missing == ["PM-099"]


def test_evaluation_refuses_anything_but_the_frozen_corpus(env, tmp_path):
    settings, emb, client = env
    rebuild([DATA], settings, emb, client)
    assert frozen_corpus_problem(_store(env), client, settings) is None
    ingest([DATA, EXAMPLES], settings, emb, client)
    problem = frozen_corpus_problem(_store(env), client, settings)
    assert "extra: ['PM-031', 'PM-032']" in problem and "make ingest-prune" in problem
    ingest([_copy_with(tmp_path, "PM-007", "## Impact\n", "## Impact\nEdited. ")], settings, emb, client, prune=True)
    assert "edited: ['PM-007']" in frozen_corpus_problem(_store(env), client, settings)
    ingest([DATA], settings, emb, client)
    assert frozen_corpus_problem(_store(env), client, settings) is None


def test_an_index_without_a_registry_is_refused(env, docs):
    from pmrag.index import build_index

    settings, emb, client = env
    store = build_index(chunk_corpus(docs), settings, emb, client)  # chunks only, as before the registry
    assert "no document registry" in frozen_corpus_problem(store, client, settings)
    assert "no document registry" in consistency_problem(store, client, settings)


def test_registry_and_chunks_must_agree(env):
    settings, emb, client = env
    ingest([DATA], settings, emb, client)
    store = _store(env)
    store._collection.delete(ids=_ids(store, "PM-004"))
    assert "registry only: ['PM-004']" in consistency_problem(store, client, settings)
    assert ingest([DATA], settings, emb, client).plan.unchanged  # the hash still matches ...
    assert consistency_problem(store, client, settings)  # ... so a plain rerun does not repair it
    rebuild([DATA], settings, emb, client)
    assert consistency_problem(_store(env), client, settings) is None


def test_fingerprint_depends_on_ids_and_text_only():
    assert corpus_fingerprint({"PM-002": "b", "PM-001": "a"}) == corpus_fingerprint({"PM-001": "a", "PM-002": "b"})
    assert corpus_fingerprint({"PM-001": "a"}) != corpus_fingerprint({"PM-001": "c"})


def test_frozen_corpus_file_matches_data_postmortems():
    """eval/corpus.json is written by `make freeze`; editing data/postmortems without it fails here."""
    shas = {s.doc_id: s.sha256 for s in load_sources([DATA])}
    frozen = frozen_corpus()
    assert shas == frozen["sha256"] and corpus_fingerprint(shas) == frozen["fingerprint"]
