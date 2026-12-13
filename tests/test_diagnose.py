import json

import pytest

from pmrag import diagnose
from pmrag.golden import Question


def test_auc_by_hand():
    # pairs (p, n): (0.9,0.5) win, (0.9,0.7) win, (0.6,0.5) win, (0.6,0.7) loss -> 3/4
    assert diagnose.roc_auc([0.9, 0.6], [0.5, 0.7]) == 0.75
    assert diagnose.roc_auc([0.5], [0.5]) == 0.5  # tie counts half


def test_threshold_sweep_reports_overlap():
    pos = [0.9, 0.8, 0.45, 0.4]
    neg = [0.5, 0.3]
    t = diagnose.threshold_sweep(pos, neg)
    assert t["highest_negative"] == 0.5
    assert t["answerable_below_highest_negative"] == 2   # 0.45 and 0.4
    # rejecting every negative needs threshold > 0.5 -> first such threshold is 0.8, keeps 2/4
    assert t["reject_all_negatives"]["threshold"] == 0.8
    assert t["reject_all_negatives"]["answerable_kept"] == 0.5
    assert 0 < t["best"]["balanced_accuracy"] <= 1


def test_classify_miss():
    assert diagnose.classify_miss(None, 4) == "not-retrieved"
    assert diagnose.classify_miss(2, 4) == "partial"
    assert diagnose.classify_miss(5, 4) == "truncated"
    assert diagnose.classify_miss(10, 4) == "truncated"
    assert diagnose.classify_miss(17, 4) == "deep"


def result_with(rows):
    return {"k": 4, "overall": {"hit@4": 0.5}, "questions": rows}


ROWS = [
    {"id": "G-01", "use_case": "debug-symptom", "relevant": ["PM-008#root-cause", "PM-008#resolution"],
     "ranked_sections": ["PM-008#summary", "PM-008#timeline", "PM-003#impact", "PM-001#summary",
                         "PM-008#root-cause", "PM-008#resolution"],
     "first_relevant_rank": 5, "recall@4": 0.0, "top1_score": 0.66},
    {"id": "G-02", "use_case": "debug-error", "relevant": ["PM-002#root-cause"],
     "ranked_sections": ["PM-002#root-cause"], "first_relevant_rank": 1, "recall@4": 1.0, "top1_score": 0.7},
    {"id": "G-25", "use_case": "negative", "ranked_sections": ["PM-026#summary"], "top1_score": 0.44},
]


def test_truncation_curve_and_kinds():
    t = diagnose.truncation(result_with(ROWS), 4)
    # G-01: recall@4 0, @6 1.0; G-02: 1 everywhere
    assert t["recall_at_k"][4] == 0.5
    assert t["recall_at_k"][6] == 1.0
    assert t["misses"] == [{"id": "G-01", "use_case": "debug-symptom", "recall@4": 0.0,
                            "first_relevant_rank": 5, "kind": "truncated"}]
    assert t["miss_counts"]["truncated"] == 1


def test_incident_hit_counts_right_incident_wrong_section():
    assert diagnose.incident_hit_at_k(result_with(ROWS), 1) == 1.0  # PM-008 summary is rank 1
    assert diagnose.incident_hit_at_k(result_with(ROWS), 4) == 1.0


def test_key_terms_drop_incident_ids_and_short_words():
    terms = diagnose.key_terms("PM-008: the cache had 50,000 entries and a TTL", "cache with 50,000 entries ttl")
    assert "cache" in terms and "entries" in terms and "50,000" not in terms
    assert all(not t.startswith("pm") for t in terms)
    assert "the" not in terms and "ttl" not in terms  # stopword / shorter than 4


def test_audit_candidates_flags_section_covering_the_answer():
    sections = {
        "PM-001#summary": "redis connection pool exhausted after autoscaling pods",
        "PM-001#root-cause": "connection pool size multiplied by pods exceeded redis maxclients",
        "PM-001#impact": "checkout errors",
    }
    q = Question("G-01", "debug-symptom", "q", "Redis connection pool exhausted after autoscaling", ("PM-001#root-cause",))
    cands = diagnose.audit_candidates([q], sections)
    assert [c["section"] for c in cands] == ["PM-001#summary"]
    assert cands[0]["coverage"] >= cands[0]["least_covered_label"]


def test_run_and_report_on_written_results(tmp_path, monkeypatch, docs):
    from pmrag.golden import load_questions

    golden = load_questions(diagnose.PROJECT_ROOT / "eval" / "golden_set.yaml")
    rows = []
    for q in golden:
        ranked = list(q.relevant_sections) or ["PM-001#summary"]
        row = {"id": q.id, "use_case": q.use_case, "relevant": list(q.relevant_sections),
               "ranked_sections": ranked, "top1_score": 0.6 if q.answerable else 0.4}
        if q.answerable:
            row.update({"first_relevant_rank": 1, "recall@4": 1.0})
        rows.append(row)
    (tmp_path / "retrieval").mkdir()
    for m in ("dense", "rerank"):
        (tmp_path / "retrieval" / f"golden_{m}.json").write_text(json.dumps(result_with(rows)))
    monkeypatch.setattr(diagnose, "RESULTS", tmp_path)
    d = diagnose.run("golden")
    assert d["threshold"]["dense"]["auc"] == 1.0          # perfectly separated in this fake data
    assert d["incident_hit"]["dense"]["hit@4"] == 1.0
    md = diagnose.report_markdown(d)
    assert "## 1." in md and "## 4. Label audit candidates" in md
    assert "/Users/" not in md


def test_review_sheet_shows_texts_and_blank_verdicts():
    sections = {"PM-001#summary": "summary text", "PM-001#root-cause": "root cause text"}
    q = Question("G-01", "debug-symptom", "Why?", "Because.", ("PM-001#root-cause",))
    cands = [{"question": "G-01", "section": "PM-001#summary", "coverage": 0.5}]
    sheet = diagnose.review_sheet(cands, [q], sections)
    assert "**Labelled `PM-001#root-cause`:** root cause text" in sheet
    assert "### Candidate `PM-001#summary` (coverage 0.50)" in sheet
    assert sheet.count("Verdict: ") == 1
