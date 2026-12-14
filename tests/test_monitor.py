"""Alert thresholds derived from a baseline run, and the sliding-window monitor."""

from __future__ import annotations

import json
import math

import pytest

from pmrag import monitor as m
from pmrag.config import Settings


def row(i, answerable=True, refused=False, top=0.6, citations=("PM-001#summary",), invalid=(), gen_ms=20000.0):
    return {"id": f"G-{i:02d}", "answerable": answerable, "refused": refused, "top_score": top,
            "context_sections": ["PM-001#summary"], "citations": list(citations) if not refused else [],
            "invalid_citations": list(invalid), "retrieval_ms": 30.0 + i, "generation_ms": gen_ms}


def baseline_result():
    rows = [row(i, top=0.50 + i / 100) for i in range(1, 21)]                      # 20 answered
    rows += [row(21, refused=True), row(22, invalid=("PM-099#summary",))]
    rows += [row(i, answerable=False, refused=True, top=0.3) for i in range(23, 31)]  # 8 negatives
    return {"method": "dense", "context": "incidents", "gen_model": "llama3.2", "prompt_version": "p",
            "questions": rows}


@pytest.fixture
def thresholds():
    return m.derive_thresholds(baseline_result(), "synthetic")


def test_rate_threshold_is_three_standard_errors():
    assert m.rate_threshold(0.2, 20) == pytest.approx(0.2 + 3 * math.sqrt(0.2 * 0.8 / 20))
    assert m.rate_threshold(0.0) == 0.0


def test_thresholds_come_from_the_baseline_rows(thresholds):
    rules = thresholds["rules"]
    assert rules["refusal_rate"]["baseline_events"] == "9/30"
    assert rules["error_rate"]["baseline"] == 0 and rules["empty_retrieval_rate"]["baseline"] == 0
    assert rules["invalid_citation_rate"]["baseline_events"] == "1/21"
    # nearest-rank p5 of the 22 answerable top scores (0.51..0.70 plus two at 0.6): the 2nd smallest
    assert rules["low_top_score"]["threshold"] == 0.52
    assert rules["generation_latency"]["threshold"] == pytest.approx(40000.0)
    assert thresholds["method"] == "dense" and thresholds["context"] == "incidents"


def test_retrieval_latency_comes_from_the_retrieval_benchmark():
    bench = {"latency_ms": {"p50": 35.0, "p95": 85.0}}
    rule = m.derive_thresholds(baseline_result(), "gen", bench, "bench")["rules"]["retrieval_latency"]
    assert rule["baseline"] == 85.0 and rule["threshold"] == 255.0 and rule["baseline_source"] == "bench"


def test_served_config_must_match_thresholds(thresholds):
    m.check_served_config(thresholds, Settings.from_env({}))
    with pytest.raises(ValueError, match="sections"):
        m.check_served_config(thresholds, Settings.from_env({"CONTEXT_MODE": "sections"}))


def ok(**kw):
    base = {"ok": True, "top_score": 0.6, "retrieval_ms": 30.0, "generation_ms": 20000.0}
    return m.Observation(**{**base, **kw})


def test_zero_baseline_rules_fire_on_the_first_event(thresholds):
    mon = m.Monitor(thresholds)
    assert mon.record(ok()) == []
    assert mon.record(ok(empty_retrieval=True, refused=True, top_score=None)) == ["empty_retrieval_rate"]
    assert "error_rate" in mon.record(m.Observation(ok=False))


def test_rate_rules_wait_for_min_requests(thresholds):
    mon = m.Monitor(thresholds)
    for _ in range(mon.min_requests - 1):
        assert "refusal_rate" not in mon.record(ok(refused=True))
    assert "refusal_rate" in mon.record(ok(refused=True))


def test_alert_resolves_when_the_window_recovers(thresholds):
    events = []
    mon = m.Monitor(thresholds, log=events.append)
    mon.record(m.Observation(ok=False))
    assert "error_rate" in mon.active
    for _ in range(thresholds["window"]):
        mon.record(ok())
    assert "error_rate" not in mon.active
    assert [e["event"] for e in events if e["alert"] == "error_rate"] == ["alert_firing", "alert_resolved"]


def test_low_top_score_fires_on_the_window_median(thresholds):
    mon = m.Monitor(thresholds)
    for _ in range(mon.min_requests):
        mon.record(ok(top_score=0.2))
    assert "low_top_score" in mon.active


def test_generation_latency_fires_on_p95(thresholds):
    mon = m.Monitor(thresholds)
    for _ in range(mon.min_requests):
        mon.record(ok(generation_ms=90000.0))
    assert "generation_latency" in mon.active and "retrieval_latency" not in mon.active


def test_snapshot_reports_every_rule(thresholds):
    mon = m.Monitor(thresholds)
    mon.record(ok())
    snap = mon.snapshot()
    assert set(snap["rules"]) == set(thresholds["rules"])
    assert snap["totals"]["requests"] == 1 and snap["alerts_firing"] == []
    json.dumps(snap)  # serialisable for the /metrics endpoint


def test_thresholds_from_a_service_calibration_file(tmp_path, monkeypatch):
    rows = [{k: v for k, v in r.items() if k != "use_case"} for r in baseline_result()["questions"]]
    calib = {"environment": "docker", "method": "dense", "context": "incidents", "gen_model": "llama3.2",
             "prompt_version": "p", "torch_threads": 2, "questions": rows}
    src = tmp_path / "calibration_docker.json"
    src.write_text(json.dumps(calib))
    monkeypatch.setattr(m, "THRESHOLDS_PATH", tmp_path / "alert_thresholds.json")
    assert m.main(["thresholds", "--from", str(src)]) == 0
    out = json.loads((tmp_path / "alert_thresholds.json").read_text())
    # retrieval latency comes from the service rows themselves (30 + i ms), not a benchmark
    assert out["rules"]["retrieval_latency"]["baseline"] == 59.0
    assert out["rules"]["retrieval_latency"]["baseline_source"] == str(src)
    m.check_served_config(out, Settings.from_env({}))
