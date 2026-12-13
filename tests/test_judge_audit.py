import pytest

from pmrag import judge_audit


def result_with_claims(n_supported, n_unsupported):
    claims = [{"claim": f"s{i}", "supported": True} for i in range(n_supported)]
    claims += [{"claim": f"u{i}", "supported": False} for i in range(n_unsupported)]
    return {"questions": [{"id": "G-01", "context_sections": ["PM-001#summary"], "claims": claims}]}


def test_sample_is_balanced_deterministic_and_numbered():
    items = judge_audit.collect_claims(result_with_claims(50, 30))
    a = judge_audit.sample(items, per_stratum=5)
    b = judge_audit.sample(judge_audit.collect_claims(result_with_claims(50, 30)), per_stratum=5)
    assert [x["claim"] for x in a] == [x["claim"] for x in b]          # fixed seed
    assert sum(x["judge_supported"] for x in a) == 5 and len(a) == 10
    assert [x["item"] for x in a] == [f"J-{i:02d}" for i in range(1, 11)]


def test_small_stratum_is_taken_whole():
    a = judge_audit.sample(judge_audit.collect_claims(result_with_claims(50, 3)), per_stratum=5)
    assert sum(not x["judge_supported"] for x in a) == 3


def test_sheet_hides_judge_verdicts():
    items = judge_audit.sample(judge_audit.collect_claims(result_with_claims(2, 2)), per_stratum=2)
    sheet = judge_audit.render_sheet(items, {"G-01": "Why?"}, {"PM-001#summary": ("PM-001: Title | Summary", "line one\nline two")})
    assert "> **[PM-001#summary] PM-001: Title | Summary**" in sheet and "> line two" in sheet
    assert sheet.count("Human: ") == 4
    assert "True" not in sheet and "False" not in sheet and "supported\": " not in sheet


def test_parse_sheet_accepts_reasons_after_the_verdict():
    text = "**J-01** a\n\nHuman: Yes(The heap dump showed it.)\n\n**J-02** b\n\nHuman: No (not stated)\n\n**J-03** c\n\nHuman: maybe\n"
    assert judge_audit.parse_sheet(text) == {"J-01": True, "J-02": False, "J-03": None}


def test_parse_sheet_reads_answers():
    text = "**J-01** a\n\nHuman: yes\n\n**J-02** b\n\nHuman: No.\n\n**J-03** c\n\nHuman: \n"
    assert judge_audit.parse_sheet(text) == {"J-01": True, "J-02": False, "J-03": None}


def test_score_by_hand():
    chosen = [
        {"item": "J-01", "question": "G-01", "claim": "a", "judge_supported": True},
        {"item": "J-02", "question": "G-01", "claim": "b", "judge_supported": True},
        {"item": "J-03", "question": "G-02", "claim": "c", "judge_supported": False},
        {"item": "J-04", "question": "G-02", "claim": "d", "judge_supported": False},
    ]
    human = {"J-01": True, "J-02": True, "J-03": True, "J-04": False}
    r = judge_audit.score(chosen, human, population={True: 90, False: 10})
    assert r["strata"]["judge_supported"]["agreement"] == 1.0
    assert r["strata"]["judge_unsupported"]["agreement"] == 0.5
    # weighted: 0.9 * 1.0 + 0.1 * 0.5 = 0.95
    assert r["estimated_agreement_all_claims"] == pytest.approx(0.95)
    assert r["judge_false_rejections"] == 1 and r["judge_false_acceptances"] == 0
    assert r["sample_agreement"] == 0.75
