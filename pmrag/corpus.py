"""Load and validate the post-mortem corpus.

Each post-mortem is a Markdown file with YAML front matter and a fixed set of
level-2 sections. Sections are the unit of labelling for evaluation: a golden-set
answer points at section IDs such as ``PM-014#root-cause``, which stay stable no
matter how the text is later chunked.

Run ``python -m pmrag.corpus`` to validate the corpus and print statistics.
"""

from __future__ import annotations

import datetime as dt
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SECTION_ORDER: tuple[str, ...] = (
    "summary",
    "impact",
    "timeline",
    "root-cause",
    "resolution",
    "action-items",
    "lessons-learned",
)
SEVERITIES = {"SEV1", "SEV2", "SEV3"}
DETECTED_BY = {"alert", "customer report"}
REQUIRED_FIELDS = ("id", "title", "date", "severity", "services", "duration_minutes", "detected_by")

ID_PATTERN = re.compile(r"^PM-\d{3}$")
SERVICE_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
TIMELINE_ENTRY = re.compile(r"^- (\d\d):(\d\d)(?: \(day (\d+)\))? ", re.MULTILINE)
CROSS_REFERENCE = re.compile(r"\bPM-\d{3}\b")
FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)


class CorpusError(ValueError):
    """Raised when one or more documents violate the corpus schema."""


@dataclass(frozen=True)
class Section:
    doc_id: str
    slug: str
    heading: str
    text: str

    @property
    def section_id(self) -> str:
        return section_id(self.doc_id, self.slug)


@dataclass(frozen=True)
class PostMortem:
    id: str
    title: str
    date: dt.date
    severity: str
    services: tuple[str, ...]
    duration_minutes: int
    detected_by: str
    path: str  # relative to the project root, never absolute
    sections: dict[str, Section] = field(default_factory=dict)

    def section(self, slug: str) -> Section:
        return self.sections[slug]


def section_id(doc_id: str, slug: str) -> str:
    return f"{doc_id}#{slug}"


def slugify(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


def timeline_span_minutes(timeline_text: str) -> int:
    """Minutes from the first to the last timeline entry.

    Entries look like ``- 14:05 ...``; a ``(day N)`` marker after the time applies
    to that entry and every later one until the next marker. A span that crosses
    midnight without day markers wraps around 24 hours.
    """
    day = 1
    minutes: list[int] = []
    for hh, mm, marker in TIMELINE_ENTRY.findall(timeline_text):
        if marker:
            day = int(marker)
        minutes.append((day - 1) * 1440 + int(hh) * 60 + int(mm))
    if len(minutes) < 2:
        raise ValueError("timeline needs at least two time-stamped entries")
    span = minutes[-1] - minutes[0]
    return span + 1440 if span < 0 else span


def _split_sections(doc_id: str, body: str) -> tuple[str, dict[str, Section]]:
    parts = re.split(r"^## +(.+?)\s*$", body, flags=re.MULTILINE)
    preamble, rest = parts[0], parts[1:]
    sections: dict[str, Section] = {}
    for heading, text in zip(rest[0::2], rest[1::2]):
        slug = slugify(heading)
        if slug in sections:
            raise CorpusError(f"{doc_id}: duplicate section '{heading}'")
        sections[slug] = Section(doc_id=doc_id, slug=slug, heading=heading.strip(), text=text.strip())
    return preamble, sections


def parse_document(text: str, rel_path: str) -> PostMortem:
    """Parse and validate one document. Raises CorpusError listing every problem found."""
    match = FRONT_MATTER.match(text)
    if not match:
        raise CorpusError(f"{rel_path}: missing YAML front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    body = match.group(2)
    problems: list[str] = []

    missing = [f for f in REQUIRED_FIELDS if f not in meta]
    if missing:
        raise CorpusError(f"{rel_path}: missing front matter fields {missing}")

    doc_id = str(meta["id"])
    if not ID_PATTERN.match(doc_id):
        problems.append(f"id {doc_id!r} does not match PM-NNN")
    if Path(rel_path).stem != doc_id:
        problems.append(f"file name {Path(rel_path).name} does not match id {doc_id}")
    if not isinstance(meta["date"], dt.date):
        problems.append(f"date {meta['date']!r} is not an ISO date")
    if meta["severity"] not in SEVERITIES:
        problems.append(f"severity {meta['severity']!r} not in {sorted(SEVERITIES)}")
    if meta["detected_by"] not in DETECTED_BY:
        problems.append(f"detected_by {meta['detected_by']!r} not in {sorted(DETECTED_BY)}")
    services = meta["services"]
    if not isinstance(services, list) or not services:
        problems.append("services must be a non-empty list")
        services = []
    for s in services:
        if not SERVICE_PATTERN.match(str(s)):
            problems.append(f"service name {s!r} is not kebab-case")

    preamble, sections = _split_sections(doc_id, body)
    expected_title = f"# {doc_id}: {meta['title']}"
    if preamble.strip() != expected_title:
        problems.append(f"H1 must be exactly {expected_title!r}")
    if tuple(sections) != SECTION_ORDER:
        problems.append(f"sections {list(sections)} must be exactly {list(SECTION_ORDER)}")
    for slug, sec in sections.items():
        if len(sec.text.split()) < 15:
            problems.append(f"section {slug} is too short ({len(sec.text.split())} words)")

    duration = meta["duration_minutes"]
    if "timeline" in sections:
        try:
            span = timeline_span_minutes(sections["timeline"].text)
            if duration != span:
                problems.append(f"duration_minutes {duration} != timeline span {span}")
        except ValueError as exc:
            problems.append(str(exc))

    if problems:
        raise CorpusError(f"{rel_path}: " + "; ".join(problems))

    return PostMortem(
        id=doc_id,
        title=str(meta["title"]),
        date=meta["date"],
        severity=meta["severity"],
        services=tuple(services),
        duration_minutes=int(duration),
        detected_by=meta["detected_by"],
        path=rel_path,
        sections=sections,
    )


def load_corpus(data_dir: Path, root: Path | None = None) -> list[PostMortem]:
    """Load every PM-*.md file in data_dir, validated and sorted by id."""
    root = root or data_dir.parent.parent
    files = sorted(data_dir.glob("PM-*.md"))
    if not files:
        raise CorpusError(f"no PM-*.md files found in {data_dir.name}/")
    docs, errors = [], []
    for path in files:
        try:
            rel = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = path.name
        try:
            docs.append(parse_document(path.read_text(encoding="utf-8"), rel))
        except CorpusError as exc:
            errors.append(str(exc))
    known = {d.id for d in docs}
    for d in docs:
        for sec in d.sections.values():
            for ref in set(CROSS_REFERENCE.findall(sec.text)) - {d.id}:
                if ref not in known:
                    errors.append(f"{d.path}: section {sec.slug} references unknown {ref}")
    if errors:
        raise CorpusError("\n".join(errors))
    return docs


def all_sections(docs: list[PostMortem]) -> list[Section]:
    return [sec for d in docs for sec in d.sections.values()]


def main() -> int:
    from pmrag.config import PROJECT_ROOT, Settings

    settings = Settings.from_env()
    try:
        docs = load_corpus(settings.data_dir, PROJECT_ROOT)
    except CorpusError as exc:
        print(f"Corpus INVALID:\n{exc}")
        return 1
    sections = all_sections(docs)
    words = [len(s.text.split()) for s in sections]
    by_sev = {sev: sum(d.severity == sev for d in docs) for sev in sorted(SEVERITIES)}
    services = sorted({s for d in docs for s in d.services})
    print(f"documents        {len(docs)}")
    print(f"sections         {len(sections)} ({len(SECTION_ORDER)} per document)")
    print(f"words            {sum(words)} total, {min(words)}-{max(words)} per section")
    print(f"severity         {by_sev}")
    print(f"date range       {min(d.date for d in docs)} .. {max(d.date for d in docs)}")
    print(f"services         {len(services)} distinct")
    print("Corpus OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
