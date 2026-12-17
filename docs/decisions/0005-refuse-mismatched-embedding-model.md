# 0005: Refuse to serve an index built with another embedding model

Status: Accepted
Date: 2026-12-15
Owner: zn920904
Live from: 2026-12-15

## Context
Written after the fact on 2026-12-16, from commits 2c73d1a and d3d1b80 and the fault-injection reports; it records only what was known then. Fault injection rebuilt the Docker index with a different embedding model (paraphrase-MiniLM-L3-v2) while the service kept embedding questions with all-MiniLM-L6-v2. Every request returned HTTP 200, /ready reported ready, and 9 of 10 answerable questions got an answer, built on a median top score of 0.215 instead of 0.639 in the control run. Only the low-top-score alert caught it, at request 10. Two of the 5 faults kept HTTP 200 and a ready /ready; the other, a slow LLM, at least made callers wait, while this one gave fast answers that looked normal.

## Options
1. Keep relying on the low-top-score alert. It does catch the fault, but only after 10 requests have been answered from the wrong neighbours.
2. Record the embedding model in the index when it is built, and refuse to serve an index whose model differs from the service's. Callers get HTTP 503 instead of a plausible wrong answer.
3. Rebuild the index automatically when the models differ. Heals itself, but hides a deployment mistake behind a silent rebuild at startup.

## Decision
Option 2. The collection records embedding_model in its metadata. At startup the service compares it with its own model; on a mismatch, /ask and /search return 503 with the reason, /ready fails its embedding_model check, and ingestion refuses to add vectors. An index that records no model is refused too, with a message to rebuild it.

## Consequences
- Good: the fault is visible from the first request, to callers and to health checks.
- Good: the same check stops incremental ingestion from mixing two models in one index.
- Bad: every index built before the change had to be rebuilt once.
- Bad: the service stays down until someone rebuilds the index; there is no automatic fallback.

## How we will know
- requests before the wrong-embedding fault raises an alert: at most 1
- alerts in the control run: at most 0

## Revisit if
- the service ever needs to serve several collections built with different models: store the model per collection and choose by collection, not refuse

## Review
No outside review: this is a solo project. The objection came from the fault-injection report: the only fault whose answers looked normal to callers and to health checks.

## Result
- Measured: Re-running the same fault returned 503 on every request and on /ready, and the error-rate alert fired at request 1, while the control run still raised no alert. The fault gave the same result after the document registry was added.
- Learned: a health check that asks whether the service is up cannot see whether it is right; check the identity of the data the service reads as well.
