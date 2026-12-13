from collections import Counter

from pmrag.chunking import ChunkConfig, chunk_corpus, chunk_document


def test_every_section_produces_at_least_one_chunk(docs):
    chunks = chunk_corpus(docs)
    covered = {c.section_id for c in chunks}
    assert covered == {s.section_id for d in docs for s in d.sections.values()}


def test_chunk_ids_are_unique_and_stable(docs):
    first = [c.chunk_id for c in chunk_corpus(docs)]
    second = [c.chunk_id for c in chunk_corpus(docs)]
    assert first == second
    assert len(set(first)) == len(first)
    assert "PM-008#root-cause/0" in first


def test_chunks_stay_inside_their_section(docs):
    doc = docs[7]  # PM-008
    for c in chunk_document(doc, ChunkConfig()):
        body = c.text.split("\n", 1)[1]
        section = doc.sections[c.metadata["section"]]
        assert body in section.text


def test_header_names_incident_and_section(docs):
    c = next(c for c in chunk_corpus(docs) if c.chunk_id == "PM-014#root-cause/0")
    assert c.text.startswith("PM-014: Schema migration locked the orders table during peak hours | Root Cause\n")


def test_header_can_be_disabled(docs):
    c = chunk_document(docs[0], ChunkConfig(with_header=False))[0]
    assert not c.text.startswith("PM-001:")


def test_body_respects_chunk_size(docs):
    config = ChunkConfig(chunk_size=300, chunk_overlap=30)
    for c in chunk_corpus(docs, config):
        body = c.text.split("\n", 1)[1]
        assert len(body) <= 300


def test_metadata_is_scalar_and_relative(docs):
    for c in chunk_corpus(docs):
        assert all(isinstance(v, (str, int, float, bool)) for v in c.metadata.values())
        assert c.metadata["source"].startswith("data/postmortems/")


def test_long_sections_are_split(docs):
    per_section = Counter(c.section_id for c in chunk_corpus(docs))
    assert max(per_section.values()) >= 2  # some sections exceed 500 characters
