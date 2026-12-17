# 0006: Derive alert thresholds from the deployment itself

Status: Accepted
Date: 2026-12-13
Owner: zn920904
Live from: 2026-12-13

## Context
Written after the fact on 2026-12-16, from commit 1a939f2 and eval/alert_thresholds.json; it records only what was known then. The service alerts on latency, errors, refusals, citations and retrieval scores over its last 20 requests. The first thresholds came from the golden generation run of the served configuration on the host, next to Ollama running the generator and the judge: retrieval p95 there was 1,628 ms (results/generation/golden_dense_incidents.json), and the commit records about 1 s of retrieval inside /ask on the host next to Ollama, from CPU contention. The calibration run inside Docker measured a retrieval p95 of 92.7 ms. A retrieval threshold of 3 times the host p95 would be about 4.9 s, too high to catch a real slowdown.

## Options
1. Keep thresholds from the host evaluation runs. Already measured, but on a different process layout, with Ollama competing for the CPU.
2. Use round numbers, such as 500 ms for retrieval and 60 s for generation. Simple, but nothing measured behind them.
3. Send the 30 golden questions through the running Docker deployment and derive every threshold from that run. Measures what is served, but needs a calibration run on each new machine.

## Decision
Option 3. make calibrate sends the golden questions through the deployment; make thresholds-service writes eval/alert_thresholds.json from that run: retrieval p95 above 3 times its baseline (92.7 ms to 278.1 ms), generation p95 above 2 times (43.9 s to 87.7 s), error and empty-retrieval rates above zero, refusal and citation rates above their baseline plus three standard errors, and a median top score below the 5th percentile of answerable questions. The service refuses to start if its configuration differs from the one the thresholds were measured on.

## Consequences
- Good: the retrieval threshold is 278 ms instead of about 4.9 s, so a real slowdown in the deployment would be caught.
- Good: the thresholds and the served configuration cannot drift apart silently.
- Bad: the numbers belong to this machine; another host needs its own calibration run.
- Bad: rules wait for 10 requests, so slow-latency and quality alerts fire at request 10 at the earliest.

## How we will know
- alerts in the fault-injection control run: at most 0
- injected faults that raise no alert: at most 0

## Revisit if
- the service moves to another machine or another retrieval method: run make calibrate and make thresholds-service again
- an alert fires in normal use with no fault behind it: re-measure before widening the threshold

## Review
No outside review: this is a solo project. The objection came from the latency investigation: the host numbers measured the laptop's contention, not the service.

## Result
- Measured: In fault injection the control run raised no alert, and each of the 5 faults raised one: errors and empty retrieval at request 1, slow generation and the wrong embedding model at request 10.
- Learned: measure thresholds on the deployment they protect; the same retrieval code on the same laptop measured a p95 of 1,628 ms on the host and 92.7 ms in Docker.
