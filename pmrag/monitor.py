"""Runtime monitoring with alert thresholds derived from a measured baseline.

    python -m pmrag.monitor thresholds   # write eval/alert_thresholds.json from the committed golden run

Every alert threshold comes from a measured run of the served configuration, not from a
guess. Two sources:

  --from <calibration>  a calibration run of the deployed service (scripts/calibrate_service.py
                        sends the 30 golden questions through POST /ask). Preferred: the
                        monitor then compares the service with itself, on the same machine.
                        On the dev laptop retrieval inside /ask took ~1 s right after an LLM
                        call (CPU shared with Ollama) against ~40 ms in an offline benchmark,
                        so offline latency numbers would page constantly.
  default               the golden-set evaluation run (results/generation/golden_*.json), with
                        retrieval latency from the offline retrieval benchmark.

The rules:

  rate rules     baseline rate p over the 30 golden questions; the alert fires when the
                 rate over the last WINDOW requests exceeds p + 3 * sqrt(p(1-p)/WINDOW),
                 i.e. more than three standard errors above what the baseline predicts.
                 With p = 0 (never seen in the baseline) a single event fires it.
  score rule     the median top retrieval score over the window falls below the 5th
                 percentile of top scores for answerable golden questions.
  latency rules  p95 over the window exceeds LATENCY_FACTOR times the baseline p95.
                 Retrieval latency comes from the retrieval benchmark of the same method
                 (results/retrieval/golden_<method>.json), not from the generation run: there
                 the judge model runs between questions and retrieval right after a judge
                 call took ~1.3 s instead of ~40 ms, which the service never does.

Rate, score and latency rules wait for MIN_REQUESTS observations so that one slow or
refused request does not page anyone; the zero-baseline rules (errors, empty retrieval)
fire on the first event because the baseline says they should never happen.

The golden set is a test mix, not production traffic, so these thresholds describe the
system as measured; they are a starting point to recalibrate on real traffic.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from pmrag.config import PROJECT_ROOT, Settings

THRESHOLDS_PATH = PROJECT_ROOT / "eval" / "alert_thresholds.json"
WINDOW = 20
MIN_REQUESTS = 10
LATENCY_FACTOR = {"retrieval_ms_p95": 3.0, "generation_ms_p95": 2.0}
SCORE_PERCENTILE = 5


@dataclass(frozen=True)
class Observation:
    """One /ask request as the monitor sees it."""
    ok: bool                       # False when the request failed (retrieval or LLM error)
    refused: bool = False
    empty_retrieval: bool = False  # the retriever returned no chunks at all
    top_score: float | None = None
    retrieval_ms: float | None = None
    generation_ms: float | None = None
    invalid_citations: int = 0
    cited: bool = True
    ts: float = field(default_factory=time.time)


# ---------------------------------------------------------------- thresholds

def rate_threshold(p: float, window: int = WINDOW) -> float:
    """Upper alert bound for a rate measured over `window` requests."""
    return p + 3 * math.sqrt(p * (1 - p) / window)


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(q / 100 * len(ordered))))
    return ordered[rank - 1]


def generation_result_path(settings: Settings) -> Path:
    suffix = "" if settings.context_mode == "sections" else f"_{settings.context_mode}"
    return PROJECT_ROOT / "results" / "generation" / f"golden_{settings.retrieval_method}{suffix}.json"


def retrieval_result_path(settings: Settings) -> Path:
    return PROJECT_ROOT / "results" / "retrieval" / f"golden_{settings.retrieval_method}.json"


def derive_thresholds(result: dict, source: str, retrieval: dict | None = None,
                      retrieval_source: str | None = None) -> dict:
    """Thresholds from one golden-set generation result and, for retrieval latency, the
    retrieval benchmark of the same method (see module docstring)."""
    rows = result["questions"]
    n = len(rows)
    answered = [r for r in rows if not r["refused"]]

    def rate_rule(events: int, total: int, what: str) -> dict:
        p = events / total if total else 0.0
        return {"kind": "rate", "baseline": round(p, 4), "baseline_events": f"{events}/{total}",
                "threshold": round(rate_threshold(p), 4), "what": what}

    answerable_scores = [r["top_score"] for r in rows if r["answerable"] and r.get("top_score") is not None]
    generation_ms = [r["generation_ms"] for r in answered] or [0.0]
    if retrieval is not None:
        base_ret = retrieval["latency_ms"]["p95"]
        ret_source = retrieval_source or "retrieval benchmark"
    else:
        base_ret = _percentile([r["retrieval_ms"] for r in rows], 95)
        ret_source = source
    base_gen = _percentile(generation_ms, 95)
    return {
        "source": source,
        "method": result["method"],
        "context": result.get("context", "sections"),
        "gen_model": result["gen_model"],
        "prompt_version": result["prompt_version"],
        "window": WINDOW,
        "min_requests": MIN_REQUESTS,
        "rules": {
            "error_rate": rate_rule(0, n, "requests that failed (retriever or LLM unavailable)"),
            "empty_retrieval_rate": rate_rule(sum(not r["context_sections"] for r in rows), n,
                                              "requests where retrieval returned no chunks"),
            "refusal_rate": rate_rule(sum(r["refused"] for r in rows), n,
                                      "answers that were the refusal sentence"),
            "no_citation_rate": rate_rule(sum(not r["citations"] for r in answered), len(answered),
                                          "non-refused answers without any citation"),
            "invalid_citation_rate": rate_rule(sum(bool(r["invalid_citations"]) for r in answered), len(answered),
                                               "non-refused answers citing a section not in their context"),
            "low_top_score": {
                "kind": "median_below", "baseline": round(statistics.median(answerable_scores), 4),
                "threshold": round(_percentile(answerable_scores, SCORE_PERCENTILE), 4),
                "what": f"median top retrieval score below the p{SCORE_PERCENTILE} of answerable golden questions"},
            "retrieval_latency": {
                "kind": "p95_above", "field": "retrieval_ms", "baseline": round(base_ret, 1),
                "baseline_source": ret_source,
                "threshold": round(base_ret * LATENCY_FACTOR["retrieval_ms_p95"], 1),
                "what": f"retrieval p95 above {LATENCY_FACTOR['retrieval_ms_p95']}x the baseline p95"},
            "generation_latency": {
                "kind": "p95_above", "field": "generation_ms", "baseline": round(base_gen, 1),
                "threshold": round(base_gen * LATENCY_FACTOR["generation_ms_p95"], 1),
                "what": f"generation p95 above {LATENCY_FACTOR['generation_ms_p95']}x the baseline p95"},
        },
    }


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found; write it with `make thresholds`")
    return json.loads(path.read_text())


def check_served_config(thresholds: dict, settings: Settings) -> None:
    """Refuse to monitor a configuration the thresholds were not measured on."""
    served = (settings.retrieval_method, settings.context_mode, settings.gen_model)
    measured = (thresholds["method"], thresholds["context"], thresholds["gen_model"])
    if served != measured:
        raise ValueError(f"alert thresholds were derived for method/context/model {measured} "
                         f"but the service runs {served}; regenerate them from a matching golden run")


# ---------------------------------------------------------------- monitor

RATE_FIELDS = {
    "error_rate": lambda o: not o.ok,
    "empty_retrieval_rate": lambda o: o.ok and o.empty_retrieval,
    "refusal_rate": lambda o: o.ok and o.refused,
    "no_citation_rate": lambda o: o.ok and not o.refused and not o.cited,
    "invalid_citation_rate": lambda o: o.ok and not o.refused and o.invalid_citations > 0,
}
# Denominators: which observations a rate is measured over.
RATE_BASE = {
    "error_rate": lambda o: True,
    "empty_retrieval_rate": lambda o: o.ok,
    "refusal_rate": lambda o: o.ok,
    "no_citation_rate": lambda o: o.ok and not o.refused,
    "invalid_citation_rate": lambda o: o.ok and not o.refused,
}


class Monitor:
    """Keeps the last `window` observations and evaluates every rule after each one."""

    def __init__(self, thresholds: dict, log=None) -> None:
        self.thresholds = thresholds
        self.window: deque[Observation] = deque(maxlen=thresholds["window"])
        self.min_requests = thresholds["min_requests"]
        self.active: dict[str, dict] = {}
        self.totals = {"requests": 0, "errors": 0, "refused": 0, "empty_retrieval": 0}
        self.started = time.time()
        self._log = log or (lambda event: None)
        self._lock = threading.Lock()

    def record(self, obs: Observation) -> list[str]:
        """Add an observation; return the names of alerts that started firing because of it."""
        with self._lock:
            self.window.append(obs)
            self.totals["requests"] += 1
            self.totals["errors"] += not obs.ok
            self.totals["refused"] += obs.ok and obs.refused
            self.totals["empty_retrieval"] += obs.ok and obs.empty_retrieval
            return self._evaluate()

    def _evaluate(self) -> list[str]:
        started = []
        for name, rule in self.thresholds["rules"].items():
            value, firing = self._check(name, rule)
            if firing and name not in self.active:
                self.active[name] = {"since": time.time(), "value": value, "threshold": rule["threshold"]}
                started.append(name)
                self._log({"event": "alert_firing", "alert": name, "value": value,
                           "threshold": rule["threshold"], "what": rule["what"]})
            elif firing:
                self.active[name]["value"] = value
            elif name in self.active:
                del self.active[name]
                self._log({"event": "alert_resolved", "alert": name, "value": value})
        return started

    def _check(self, name: str, rule: dict) -> tuple[float | None, bool]:
        obs = list(self.window)
        if rule["kind"] == "rate":
            base = [o for o in obs if RATE_BASE[name](o)]
            if not base:
                return None, False
            value = sum(RATE_FIELDS[name](o) for o in base) / len(base)
            if rule["baseline"] == 0:  # never happens in the baseline: one event is an incident
                return round(value, 4), value > 0
            return round(value, 4), len(obs) >= self.min_requests and value > rule["threshold"]
        if rule["kind"] == "median_below":
            scores = [o.top_score for o in obs if o.ok and o.top_score is not None]
            if len(scores) < self.min_requests:
                return None, False
            value = statistics.median(scores)
            return round(value, 4), value < rule["threshold"]
        if rule["kind"] == "p95_above":
            values = [getattr(o, rule["field"]) for o in obs if o.ok and getattr(o, rule["field"])]
            if len(values) < self.min_requests:
                return None, False
            value = _percentile(values, 95)
            return round(value, 1), value > rule["threshold"]
        raise ValueError(f"unknown rule kind {rule['kind']!r}")

    def snapshot(self) -> dict:
        with self._lock:
            rules = {}
            for name, rule in self.thresholds["rules"].items():
                value, firing = self._check(name, rule)
                rules[name] = {"value": value, "threshold": rule["threshold"], "baseline": rule["baseline"],
                               "firing": name in self.active}
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "totals": dict(self.totals),
                "window": {"size": len(self.window), "capacity": self.window.maxlen,
                           "min_requests": self.min_requests},
                "alerts_firing": sorted(self.active),
                "rules": rules,
                "thresholds_source": self.thresholds["source"],
            }


# ---------------------------------------------------------------- command line

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pmrag.monitor")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("thresholds", help="derive eval/alert_thresholds.json from a measured run")
    t.add_argument("--from", dest="source", help="a calibration run of the deployed service (results/service/*.json)")
    args = parser.parse_args(argv)
    if args.source:
        path = Path(args.source)
        if not path.exists():
            print(f"error: {args.source} not found", file=sys.stderr)
            return 1
        thresholds = derive_thresholds(json.loads(path.read_text()), args.source)
        return _write(thresholds)
    settings = Settings.from_env()
    path = generation_result_path(settings)
    if not path.exists():
        print(f"error: {path.relative_to(PROJECT_ROOT)} not found", file=sys.stderr)
        return 1
    ret_path = retrieval_result_path(settings)
    if not ret_path.exists():
        print(f"error: {ret_path.relative_to(PROJECT_ROOT)} not found", file=sys.stderr)
        return 1
    thresholds = derive_thresholds(json.loads(path.read_text()), str(path.relative_to(PROJECT_ROOT)),
                                   json.loads(ret_path.read_text()), str(ret_path.relative_to(PROJECT_ROOT)))
    return _write(thresholds)


def _write(thresholds: dict) -> int:
    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2) + "\n")
    shown = THRESHOLDS_PATH.relative_to(PROJECT_ROOT) if THRESHOLDS_PATH.is_relative_to(PROJECT_ROOT) else THRESHOLDS_PATH.name
    print(f"written to {shown} from {thresholds['source']}")
    print(f"window {WINDOW} requests, rate/score/latency rules wait for {MIN_REQUESTS}")
    for name, rule in thresholds["rules"].items():
        extra = f" ({rule['baseline_events']})" if "baseline_events" in rule else ""
        print(f"  {name:<22} baseline {rule['baseline']}{extra:<10} threshold {rule['threshold']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

