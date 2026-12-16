"""Fault-injection harness: summary, report and the slow proxy (no Docker needed)."""

from __future__ import annotations

import importlib.util
import socket
import threading
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("fault_inject", Path(__file__).parent.parent / "scripts" / "fault_inject.py")
fi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fi)


def row(n, status=200, refused=False, top=0.6, alerts=(), answerable=True):
    return {"n": n, "id": f"G-{n:02d}", "answerable": answerable, "status": status, "refused": refused,
            "top_score": top, "alerts_firing": list(alerts)}


def test_summary_records_first_request_of_each_alert_and_silence():
    rows = [row(1, refused=True, top=None, alerts=["empty_retrieval_rate"]),
            row(2, refused=True, top=None, alerts=["empty_retrieval_rate"]),
            row(3, refused=True, top=None, alerts=["empty_retrieval_rate", "refusal_rate"])]
    s = fi.summarize("empty_index", rows, ready_status=200)
    assert s["silent"] is True
    assert s["alerts_first_fired_at_request"] == {"empty_retrieval_rate": 1, "refusal_rate": 3}
    assert s["answerable_refused"] == 3 and s["median_top_score"] is None


def test_loud_failures_are_not_silent():
    s = fi.summarize("vector_db_down", [row(1, status=503, alerts=["error_rate"])], ready_status=503)
    assert s["silent"] is False and s["http_statuses"] == [503]


def test_report_lists_every_scenario():
    results = [fi.summarize("control", [row(1), row(2, top=0.4)], 200),
               fi.summarize("llm_down", [row(1, status=503, alerts=["error_rate"])], 503)]
    report = fi.render_report(results)
    assert "| control | 200 | 200 | yes | 0/2 | 0.500 | none |" in report
    assert "error_rate (#1)" in report


def _echo_server():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()

    def serve():
        while True:
            conn, _ = srv.accept()
            data = conn.recv(65536)
            conn.sendall(b"echo:" + data)
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1]


def _send(port, payload):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(payload)
        return s.recv(65536)


@pytest.mark.parametrize("payload,delayed", [(b"POST /api/chat HTTP/1.1\r\n\r\n", True),
                                             (b"GET /api/tags HTTP/1.1\r\n\r\n", False)])
def test_slow_proxy_delays_only_chat_requests(payload, delayed):
    upstream = _echo_server()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with fi.SlowProxy(delay=0.6, port=port, upstream=upstream):
        start = time.perf_counter()
        reply = _send(port, payload)
        took = time.perf_counter() - start
    assert reply == b"echo:" + payload
    assert (took >= 0.6) is delayed
