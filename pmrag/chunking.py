"""Split post-mortems into chunks for indexing.

Chunks never cross a section boundary, so every chunk belongs to exactly one section
and retrieval results can be scored against section-level labels. Each chunk starts
with a short header (incident ID, title and section name) so a chunk such as a bare
timeline line still carries what incident it belongs to.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from pmrag.corpus import PostMortem


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = 500      # characters of section body per chunk
    chunk_overlap: int = 50
    with_header: bool = True   # prefix "PM-008: <title> | <Section>" to each chunk

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str        # "<section_id>/<index>", stable across rebuilds
    section_id: str      # "PM-008#root-cause"
    doc_id: str
    text: str            # what gets embedded and shown to the LLM
    metadata: dict       # scalar values only (vector store requirement)


def chunk_document(doc: PostMortem, config: ChunkConfig) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap
    )
    chunks: list[Chunk] = []
    for section in doc.sections.values():
        header = f"{doc.id}: {doc.title} | {section.heading}\n" if config.with_header else ""
        for i, piece in enumerate(splitter.split_text(section.text)):
            chunk_id = f"{section.section_id}/{i}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                section_id=section.section_id,
                doc_id=doc.id,
                text=header + piece,
                metadata={
                    "chunk_id": chunk_id,
                    "section_id": section.section_id,
                    "section": section.slug,
                    "doc_id": doc.id,
                    "title": doc.title,
                    "date": doc.date.isoformat(),
                    "severity": doc.severity,
                    "services": ",".join(doc.services),
                    "source": doc.path,
                    "chunk_index": i,
                },
            ))
    return chunks


def chunk_corpus(docs: list[PostMortem], config: ChunkConfig | None = None) -> list[Chunk]:
    config = config or ChunkConfig()
    return [c for d in docs for c in chunk_document(d, config)]
