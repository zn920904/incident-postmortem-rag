# Commands

Every `make` target, grouped by when you need it, with what it does and what it writes.
Targets marked **Ollama** call the local LLM and need `ollama serve` running with
`llama3.2` (generation) and `qwen2.5:7b` (judge) pulled. Targets marked **Docker** need
Docker Desktop running.

## Setup

| Command | What it does |
|---|---|
| `make install` | Installs CPU-only torch 2.2.2, then the pinned runtime and dev dependencies |
| `cp .env.example .env` | Creates the local configuration; set `API_KEY` (the file shows how to generate one). `.env` is git-ignored |
| `make check-env` | Prints library versions and checks that Ollama and both models are reachable |
| `make corpus` | Validates the 30 post-mortems (front matter, sections, cross-references) and prints statistics |

## Index

| Command | What it does |
|---|---|
| `make index` | Rebuilds the local Chroma index in `chroma_db/` from `data/postmortems/`: the frozen evaluation corpus |
| `make ingest` | Adds new and changed post-mortems without a rebuild; keeps indexed incidents that are not in the given files |
| `make ingest INGEST_PATHS="data/postmortems examples/new_postmortems"` | Ingests from several folders (the example adds two incidents) |
| `make ingest-prune` | Like `make ingest`, and removes indexed incidents that are not in the given files |
| `python -m pmrag.ingest --dry-run ...` | Reports what would be added, changed or removed, and writes nothing |
| `make ingest-verify` | Builds two in-memory indexes, one incrementally and one in full, and checks they are identical; writes `reports/ingest_equivalence.md` |

To ingest into the Docker deployment instead of `chroma_db/`, point the command at its
Chroma port, then restart the API so it reloads the incidents:

```bash
CHROMA_HOST=127.0.0.1 CHROMA_PORT=8001 make ingest INGEST_PATHS="data/postmortems examples/new_postmortems"
docker compose restart app
```

## Tests and gates

| Command | What it does |
|---|---|
| `make test` | Unit tests; no models, no LLM, no index needed |
| `make gate` | 12 regression gates: live retrieval for six methods against `eval/baseline.json`, an exactness check against brute-force search, and replay of the committed generation runs (needs `make index`) |
| `make ci` | Everything CI runs, in order |
| `make hygiene` | Scans tracked files and commit authors for secrets, personal data and absolute paths |
| `python -m pmrag.gates exactness` | Lists golden questions whose dense top 20 misses a true nearest neighbour |

## Evaluation

The golden set is used for every comparison; the holdout targets were run once, at the
end, and are kept only so the results can be reproduced.

| Command | What it does |
|---|---|
| `make eval-retrieval` | Dense retrieval on the golden set → `results/retrieval/golden_dense.json` |
| `make compare` | All six retrieval methods on the golden set, with latency → `reports/compare_golden.md` |
| `make diagnose` | Threshold, top-K truncation, incident-level and label-audit diagnostics from the committed results; loads no model → `reports/diagnose_golden.md` |
| `make eval-filters` | Retrieval with and without the service filter of `eval/filter_set.yaml` → `reports/filters.md` |
| `make judge-calibration` | **Ollama.** Judge agreement with the 40 hand-labelled claims |
| `make smoke-generation` | **Ollama.** Answers and judges the first 3 golden questions; writes nothing |
| `make eval-generation` | **Ollama**, slow. Answers and judges all golden questions with the top 4 sections as context |
| `make eval-generation-incidents` | **Ollama**, slow. The same with the top 2 whole incidents as context (the served configuration) |
| `make judge-audit-sheet` | Samples 40 judged claims into a blind review sheet for a human |
| `make judge-audit-score` | Compares the filled sheet with the judge's verdicts → `results/judge_audit/score.json` |
| `make holdout-retrieval` | One-time: all methods on the holdout set → `reports/compare_holdout.md` |
| `make holdout-generation` | One-time, **Ollama**: generation on the holdout set in both context modes |
| `make baseline` | Writes `eval/baseline.json` from the committed golden results (a deliberate step; commit it) |
| `make freeze` | Re-fingerprints the frozen evaluation sets and the corpus; only for a deliberate change logged in `eval/CHANGELOG.md` |

## Service

| Command | What it does |
|---|---|
| `make up` | **Docker.** Builds and starts the API and Chroma; the index is built on first start. Open <http://localhost:8080> |
| `make down` | Stops the containers; the Chroma volume is kept |
| `make logs` | Follows the API's JSON logs (Ctrl+C stops following, not the service) |
| `make smoke` | Health, readiness, one answerable and one unanswerable question, metrics, and a request without a key |
| `make serve` | Runs the API on the host on port 8080, using `chroma_db/` and `.env` |
| `make probe` | Retrieval latency inside the running service, back to back and with gaps |

## Monitoring and faults

| Command | What it does |
|---|---|
| `make calibrate` | **Docker, Ollama.** Sends the 30 golden questions through the running service → `results/service/calibration_docker.json` |
| `make thresholds-service` | Alert thresholds from that calibration run → `eval/alert_thresholds.json` |
| `make thresholds` | Alert thresholds from the golden generation run instead (host measurements) |
| `make faults` | **Docker, Ollama**, about 30 min. A control run and five injected faults → `reports/fault_injection.md` |
| `python scripts/fault_inject.py --only wrong_embedding --tag NAME` | One scenario; results go to files tagged `NAME` instead of replacing the committed ones |

## Calling the API

```bash
set -a; source .env; set +a      # export API_KEY from .env into this shell

curl -s localhost:8080/ready | python -m json.tool

curl -s -X POST localhost:8080/search -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "image workers OOMKilled after a library upgrade"}'

curl -s -X POST localhost:8080/ask -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"question": "Why did checkout time out?", "services": ["checkout-api"], "severity": ["SEV1"]}'

curl -s localhost:8080/filters -H "X-API-Key: $API_KEY"
curl -s localhost:8080/metrics -H "X-API-Key: $API_KEY"
```
