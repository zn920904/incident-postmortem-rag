# Incident Post-Mortem RAG & Evaluation Harness

A retrieval-augmented question-answering service over an engineering team's incident
post-mortems, built around the question every RAG demo skips: **how do you know the
answers are right, and how do you notice when they stop being right?**

Python · LangChain · ChromaDB · sentence-transformers · Ollama · FastAPI · Docker Compose ·
pytest · GitHub Actions. Everything runs locally and costs nothing: local embeddings and
re-ranker, a local LLM for answers and another for judging.

## Problem

Teams that run production systems write a post-mortem after every incident. After a
few dozen of them, the knowledge is there but nobody can find it when it matters:

- **On-call debugging.** An engineer paged at night describes a symptom ("pods keep
  getting OOMKilled but there are no Java errors", "`x509: certificate has expired`
  from the gateway") and needs the root cause and fix of similar past incidents, fast.
- **Writing and reviewing post-mortems.** Is this the second time the same failure
  pattern has hit us? Which action items from earlier incidents are still open?
- **Checking a risky change.** Before lowering a DNS TTL, adding a constraint to a large
  table or changing Kafka consumer settings: has a change like this caused an incident?
- **Onboarding.** What incidents has the orders database had, and why?

This project answers those questions with retrieval-augmented generation over a corpus
of post-mortems, and every answer cites the incident and section it came from so the
engineer can verify it. When the post-mortems do not contain the answer, the service says
so instead of guessing.

An answer that looks right is not enough, so the core of the project is the evaluation
harness: a golden question set committed before any retrieval code, retrieval metrics
implemented from scratch, LLM-as-judge faithfulness scoring with an audited judge,
regression gates in CI, and a deployment whose alerts were tested by injecting faults.

All data is synthetic: 30 post-mortems of a fictional company; see
[data/README.md](data/README.md).

## Architecture

```mermaid
flowchart TB
    subgraph build["Index (make index / python -m pmrag.ingest)"]
        PM["data/postmortems/*.md<br/>30 incidents"] --> VAL["validate<br/>front matter, sections"]
        VAL --> CHK["chunk by section<br/>500 chars, 50 overlap"]
        CHK --> EMB["embed<br/>all-MiniLM-L6-v2"]
    end

    subgraph store["Chroma (Docker)"]
        CH[("chunks<br/>exact search")]
        REG[("document registry<br/>text + SHA-256")]
    end

    EMB --> CH
    VAL --> REG

    subgraph svc["FastAPI service (Docker)"]
        UI["web page<br/>GET /"] --> API["/search · /ask<br/>X-API-Key"]
        API --> RET["retriever<br/>dense · BM25 · hybrid · re-rank<br/>service / severity filters"]
        RET --> PROMPT["context + prompt<br/>cite or refuse"]
        PROMPT --> LLM["Ollama llama3.2<br/>(host)"]
        API --> MON["monitor<br/>20-request window<br/>baseline-derived alerts"]
    end

    CH --> RET
    REG --> RET

    subgraph evalh["Evaluation harness"]
        GOLD["frozen golden set (30)<br/>holdout set (12)"] --> MET["Recall@K · MRR · NDCG<br/>written from scratch"]
        GOLD --> JUDGE["LLM judge qwen2.5:7b<br/>calibrated + audited"]
        MET --> GATE["regression gates<br/>GitHub Actions"]
        JUDGE --> GATE
    end

    RET -.-> MET
    LLM -.-> JUDGE
```

- **Index.** Each post-mortem is validated (front matter, the seven required sections,
  cross-references), split by section, then into 500-character chunks, and embedded.
  Chroma holds the chunks and a small registry with each incident's full text and hash,
  so new or changed post-mortems are ingested without a rebuild and the service reads
  everything it serves from the index.
- **Retrieval.** Six methods behind one interface: dense, BM25, hybrid (reciprocal-rank
  fusion, plain and weighted), and cross-encoder re-ranking on top of dense or hybrid.
  Dense search is exact (HNSW `ef=200`, checked against brute-force cosine by a gate).
  Optional filters by service and severity narrow the candidate incidents first.
- **Generation.** The top incidents go to a local LLM with a prompt that requires a
  citation for every claim and a fixed refusal sentence when the context has no answer.
  Citations outside the given context are detected and reported.
- **Service.** FastAPI with API-key auth, readiness checks (index, exact search, embedding
  model, document registry, Ollama), JSON logs, a static web page, and a monitor that
  compares a rolling window of requests with thresholds measured on the deployment
  itself.

## Quickstart

Prerequisites: Docker Desktop, and [Ollama](https://ollama.com) running on the host with
`ollama pull llama3.2`.

```bash
cp .env.example .env    # then set API_KEY (the file shows how to generate one)
make up                 # build and start the API and Chroma; the index is built on first start
```

Open <http://localhost:8080>, paste the `API_KEY` value, and ask a question, for example
*"Pods of a JVM service keep restarting with OOMKilled, but the logs show no
OutOfMemoryError. Have we seen this before?"* `make smoke` runs the same checks from the
command line; `make down` stops everything.

Working on the code (Python 3.11):

```bash
make install            # CPU-only torch, then pinned dependencies
make index              # build the local index from data/postmortems
make test               # 230 unit tests, no models or LLM needed
make gate               # 12 regression gates against eval/baseline.json
```

Every command is listed with what it does in [COMMANDS.md](COMMANDS.md).

### API

| Endpoint | Key | Purpose |
|---|---|---|
| `GET /` | no | Web page: quick search, generated answers, citations, filters, alerts |
| `GET /health` | no | Liveness (Docker health check) |
| `GET /ready` | no | Index, exact search, embedding model, document registry, Ollama |
| `POST /search` | yes | Ranked sections without generation (about 35 ms) |
| `POST /ask` | yes | Answer with citations, context sections, timings and refusal flag |
| `GET /filters` | yes | Services and severities to filter on, with incident counts |
| `GET /sections/{id}` | yes | Text of one section, e.g. `PM-008%23root-cause` |
| `GET /metrics` | yes | Window statistics, totals, firing alerts, served configuration |

```bash
curl -s -X POST localhost:8080/ask -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "Why did checkout time out?", "services": ["checkout-api"], "severity": ["SEV1"]}'
```

## Evaluation

### How it is measured

- **Frozen sets.** A golden set (30 questions: 24 answerable, 6 that the corpus cannot
  answer) and a holdout set (12 questions) were written and committed before any
  retrieval code. Labels are the minimal sections an engineer must read. The sets are
  fingerprinted; a test fails if they change without an entry in
  [eval/CHANGELOG.md](eval/CHANGELOG.md). The holdout set was used once, at the end.
- **Retrieval metrics.** Recall@K, hit@K, MRR and NDCG are implemented from scratch
  ([pmrag/metrics.py](pmrag/metrics.py)) and scored at section level after
  de-duplicating chunks.
- **Answer quality.** An LLM judge (qwen2.5:7b, a different model from the generator)
  splits each answer into claims and checks each against the context (faithfulness) and
  the expected answer (correctness). The judge was calibrated on 40 hand-labelled claims,
  then audited on claims from real answers.
- **Regression gates.** CI rebuilds the index and re-runs live retrieval for all six
  methods against [eval/baseline.json](eval/baseline.json) (tolerance 0.05), checks that
  dense search is exact, and replays the committed generation runs (prompt hashes,
  refusal and citation parsing, summary recomputation).

### Results

Retrieval on the golden set (24 answerable questions, K = 4;
[reports/compare_golden.md](reports/compare_golden.md)):

| Method | Recall@4 | Hit@4 | MRR | NDCG@4 | p50 latency | vs dense |
|---|---|---|---|---|---|---|
| dense | 0.354 | 0.500 | 0.289 | 0.244 | 31.6 ms | 1.0× |
| BM25 | 0.375 | 0.542 | 0.305 | 0.261 | 0.7 ms | <0.1× |
| hybrid (RRF) | 0.323 | 0.458 | 0.313 | 0.238 | 34.2 ms | 1.1× |
| hybrid, weighted | 0.344 | 0.542 | 0.349 | 0.260 | 32.6 ms | 1.0× |
| dense + re-rank | **0.448** | **0.708** | 0.409 | **0.350** | 150.0 ms | 4.7× |
| hybrid + re-rank | **0.448** | **0.708** | 0.410 | **0.350** | 153.4 ms | 4.9× |

Holdout set, run once at the end (10 answerable questions;
[reports/compare_holdout.md](reports/compare_holdout.md)): Recall@4 dense 0.20, BM25 0.30,
hybrid 0.20, weighted hybrid 0.25, **re-rank 0.50** (hit@4 0.70, at 4.0× the dense latency).

Answers on the golden set (llama3.2, judged by qwen2.5:7b):

| Context given to the model | Faithfulness | Correctness | Negatives refused | False refusals | Invalid citations |
|---|---|---|---|---|---|
| top 4 sections | 0.803 | 0.435 | 6 / 6 | 1 | 2 |
| top 2 whole incidents (served) | 0.802 | 0.493 | 6 / 6 | 0 | 10 |

Full reports: [reports/](reports/).

### What the evaluation found

- **Hybrid search did not help.** Fusing BM25 with dense retrieval lowered Recall@4 from
  0.354 to 0.323 on the golden set and tied dense on the holdout set. Re-ranking with a
  cross-encoder was the only change that helped on both sets, at 4–5× the retrieval
  latency.
- **The right incident, the wrong section.** Dense retrieval puts a section of a relevant
  incident in the top 4 for 23 of 24 questions (incident hit@4 0.958), but a labelled
  section for only 12 (section hit@4 0.500). Most misses are near the cut-off: for 7
  questions the first relevant section is ranked 5 to 10, and Recall rises from 0.354 at
  K = 4 to 0.604 at K = 6 ([reports/diagnose_golden.md](reports/diagnose_golden.md)). That
  is why giving the model whole incidents raised correctness, and why filtering by service
  helped only 2 of 14 questions ([reports/filters.md](reports/filters.md)).
- **A score threshold cannot cleanly separate answerable from unanswerable questions.**
  The top dense score ranks them well overall (AUC 0.94), but 8 of 24 answerable questions
  score at or below the highest-scoring negative, so a threshold that rejects every
  negative would also reject a third of the answerable questions. Refusal is left to the
  model, which refused all 6 negatives.
- **The judge is less reliable than its calibration suggested.** It agreed with all 40
  hand-labelled calibration claims, but a blind review of 40 claims from real answers
  puts its agreement with a human at about 75%; most disagreements were supported claims
  it rejected, so faithfulness is more likely under- than over-stated
  ([results/judge_audit/score.json](results/judge_audit/score.json)).
- **Approximate search silently lost results.** Default HNSW settings missed true
  nearest neighbours on 8 of 30 golden questions; search is now exact and a gate checks
  it against brute force.

The decisions that followed from these findings, with the options weighed and what each
cost, are recorded in [docs/decisions/](docs/decisions/).

## Operating it

- **Alerts from measurements.** Thresholds come from sending the 30 golden questions
  through the Docker deployment ([eval/alert_thresholds.json](eval/alert_thresholds.json))
  and are checked over the last 20 requests, starting at the 10th: any error or empty
  retrieval; refusal, missing-citation and invalid-citation rates above their baseline
  plus three standard errors (refusals: 0.20 → 0.47); a median top score below the p5 of
  answerable questions (0.47); retrieval p95 above 3× its baseline (92.7 → 278 ms) and
  generation p95 above 2× (43.9 → 87.7 s).
  The service refuses to start if its configuration does not match the one the
  thresholds were measured on.
- **Fault injection.** [scripts/fault_inject.py](scripts/fault_inject.py) restarts the
  deployment, injects one fault and sends 12 golden questions
  ([reports/fault_injection.md](reports/fault_injection.md)):

  | Fault | HTTP | `/ready` | Answerable refused | First alert (request #) |
  |---|---|---|---|---|
  | none (control) | 200 | 200 | 0 / 10 | none |
  | LLM down | 503 | 503 | – | error rate (1) |
  | vector DB down | 503 | 503 | – | error rate (1) |
  | empty index | 200 | 503 | 10 / 10 | empty retrieval (1), refusal rate (10) |
  | **wrong embedding model** | **200** | **200** | 1 / 10 | **only low top score (10)** |
  | slow LLM (+90 s) | 200 | 200 | 0 / 10 | generation latency (10) |

  The wrong-embedding-model fault was silent: every request succeeded, `/ready` said
  ready and 9 of 10 answerable questions got an answer, built on a median top score of
  0.22 instead of 0.64. The index now records the model it was built with and the service
  refuses to serve a mismatched index, so the same fault returns 503 from the first
  request ([reports/fault_injection_embedding-check.md](reports/fault_injection_embedding-check.md)).
- **Incremental ingestion.** `python -m pmrag.ingest` adds new and changed post-mortems
  without a rebuild (2 incidents in 0.55 s against 7.7 s for a full rebuild). An index
  built incrementally was verified identical to a full rebuild, down to the vectors and
  the top-20 results of every golden question under all six methods
  ([reports/ingest_equivalence.md](reports/ingest_equivalence.md)). Evaluations and
  gates refuse any index that is not the frozen corpus.

## Limitations

- **Small, synthetic corpus.** 30 post-mortems and 30 + 12 questions show direction, not
  precise effect sizes; one question is worth 0.04 of Recall@4.
- **Single machine.** The service runs one instance on a laptop CPU; latency numbers are
  from that machine, and there is no load or throughput testing.
- **Judge reliability.** About 75% agreement with human review on real claims; treat
  faithfulness and correctness as indicators, not ground truth.
- **Exact service names.** Filters match service names exactly; `orders-db` does not
  include `orders-db-replica`.
- **Intel macOS pins.** torch 2.2.2 and numpy 1.26 are the last releases for Intel Macs,
  which keeps several dependencies on older versions, some with published security
  advisories (transformers, sentence-transformers, LangChain, Chroma). The service binds to
  localhost and does not use the LangChain and transformers code paths named in them. An
  upgrade to transformers 5, sentence-transformers 5 and LangChain 1.x resolves for both
  platforms and passes the unit tests, but has not yet been validated against the
  retrieval gates. Chroma has no fixed release yet.

## Project layout

```text
data/postmortems/    30 synthetic post-mortems (Markdown + YAML front matter)
docs/decisions/      decision records: options, tradeoffs, targets and results
eval/                frozen golden, holdout, judge-calibration and filter sets; baseline; thresholds
pmrag/               corpus, chunking, index, ingest, retrieval, pipeline, judge, metrics, gates, monitor, API
pmrag/static/        the web page (no framework)
scripts/             hygiene check, smoke test, latency probe, calibration, fault injection
tests/               unit tests and regression gates
reports/, results/   committed evaluation reports and raw results
```
