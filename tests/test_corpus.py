import datetime as dt
import re

import pytest

from pmrag.config import PROJECT_ROOT, Settings
from pmrag.corpus import (
    SECTION_ORDER,
    CorpusError,
    load_corpus,
    parse_document,
    section_id,
    timeline_span_minutes,
)

DATA_DIR = Settings.from_env({}).data_dir


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(DATA_DIR, PROJECT_ROOT)


# ---------------------------------------------------------------- real corpus

def test_corpus_has_thirty_contiguous_ids(corpus):
    assert [d.id for d in corpus] == [f"PM-{i:03d}" for i in range(1, 31)]


def test_every_document_has_all_sections_in_order(corpus):
    for d in corpus:
        assert tuple(d.sections) == SECTION_ORDER, d.id


def test_dates_are_unique_and_in_range(corpus):
    dates = [d.date for d in corpus]
    assert len(set(dates)) == len(dates)
    assert all(dt.date(2025, 1, 1) <= d <= dt.date(2026, 12, 31) for d in dates)


def test_paths_are_relative(corpus):
    for d in corpus:
        assert not d.path.startswith("/"), d.path
        assert d.path == f"data/postmortems/{d.id}.md"


def test_titles_are_unique(corpus):
    titles = [d.title.lower() for d in corpus]
    assert len(set(titles)) == len(titles)


def test_every_severity_is_represented(corpus):
    assert {d.severity for d in corpus} == {"SEV1", "SEV2", "SEV3"}


def test_section_ids_are_unique_and_stable(corpus):
    ids = [s.section_id for d in corpus for s in d.sections.values()]
    assert len(ids) == len(set(ids)) == 30 * len(SECTION_ORDER)
    assert "PM-014#root-cause" in ids


def test_corpus_is_synthetic_only(corpus):
    # Every domain in the corpus must use the reserved .example TLD.
    domain = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)+\.(?:com|net|org|io|co)\b")
    for d in corpus:
        for sec in d.sections.values():
            assert not domain.search(sec.text), f"{sec.section_id} mentions a real-looking domain"


# ---------------------------------------------------------------- parser unit tests

VALID = """---
id: PM-999
title: Sample incident
date: 2026-01-01
severity: SEV3
services: [sample-service]
duration_minutes: 30
detected_by: alert
---

# PM-999: Sample incident

## Summary
{filler}
## Impact
{filler}
## Timeline
- 10:00 Something starts and {filler}
- 10:30 Something ends and {filler}
## Root Cause
{filler}
## Resolution
{filler}
## Action Items
{filler}
## Lessons Learned
{filler}
"""
FILLER = "this sentence exists only to give the section enough words for the minimum length check."


def make_doc(**replace) -> str:
    text = VALID.replace("{filler}", FILLER)
    for old, new in replace.items():
        text = text.replace(old, new)
    return text


def test_valid_document_parses():
    doc = parse_document(make_doc(), "data/postmortems/PM-999.md")
    assert doc.id == "PM-999"
    assert doc.date == dt.date(2026, 1, 1)
    assert doc.section("root-cause").section_id == "PM-999#root-cause"


@pytest.mark.parametrize("old, new, message", [
    ("severity: SEV3", "severity: SEV9", "severity"),
    ("duration_minutes: 30", "duration_minutes: 45", "timeline span 30"),
    ("services: [sample-service]", "services: [Sample_Service]", "kebab-case"),
    ("## Root Cause", "## Cause", "sections"),
    ("# PM-999: Sample incident", "# Sample incident", "H1"),
    ("detected_by: alert", "detected_by: pager", "detected_by"),
])
def test_invalid_documents_are_rejected(old, new, message):
    with pytest.raises(CorpusError, match=message):
        parse_document(make_doc(**{old: new}), "data/postmortems/PM-999.md")


def test_file_name_must_match_id():
    with pytest.raises(CorpusError, match="does not match id"):
        parse_document(make_doc(), "data/postmortems/PM-123.md")


def test_unknown_cross_reference_is_rejected(tmp_path):
    folder = tmp_path / "data" / "postmortems"
    folder.mkdir(parents=True)
    text = make_doc(**{"## Lessons Learned\n": "## Lessons Learned\nSee PM-555 for a related story. "})
    (folder / "PM-999.md").write_text(text)
    with pytest.raises(CorpusError, match="unknown PM-555"):
        load_corpus(folder, tmp_path)


@pytest.mark.parametrize("timeline, expected", [
    ("- 10:00 a\n- 10:45 b", 45),
    ("- 23:50 a\n- 00:20 b", 30),
    ("- 08:00 (day 1) a\n- 09:00 b\n- 10:00 (day 2) c\n- 11:00 d", 1620),
])
def test_timeline_span(timeline, expected):
    assert timeline_span_minutes(timeline) == expected


def test_section_id_format():
    assert section_id("PM-001", "root-cause") == "PM-001#root-cause"
