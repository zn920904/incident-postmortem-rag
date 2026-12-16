PYTHON ?= python

# torch 2.2.2: last release with Intel macOS wheels. On Linux use the CPU-only index
# so pip does not pull multi-GB CUDA builds.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
TORCH_INDEX := --index-url https://download.pytorch.org/whl/cpu
endif

.PHONY: install test hygiene check-env corpus freeze index eval-retrieval judge-calibration eval-generation smoke-generation compare diagnose judge-audit-sheet judge-audit-score eval-generation-incidents holdout-retrieval holdout-generation baseline gate ci thresholds serve up down logs smoke probe calibrate thresholds-service faults eval-filters ingest ingest-prune ingest-verify

install:  ## Install torch, then pinned runtime and dev dependencies
	$(PYTHON) -m pip install torch==2.2.2 $(TORCH_INDEX)
	$(PYTHON) -m pip install -r requirements-dev.txt

test:  ## Run the test suite (no LLM calls, no regression gates)
	$(PYTHON) -m pytest -m "not llm and not gate"

hygiene:  ## Scan tracked files and commit authors for secrets, personal data and stray text
	$(PYTHON) scripts/check_hygiene.py

check-env:  ## Print library versions and check that Ollama and the required models are reachable
	$(PYTHON) scripts/check_env.py

corpus:  ## Validate the post-mortem corpus and print statistics
	$(PYTHON) -m pmrag.corpus

freeze:  ## Re-fingerprint the frozen evaluation sets (only for a deliberate, logged change)
	$(PYTHON) scripts/freeze_eval_sets.py

index:  ## Chunk the corpus, embed it and rebuild the local Chroma index (the frozen evaluation corpus)
	$(PYTHON) -m pmrag.index

# Files or directories to ingest; e.g. make ingest INGEST_PATHS="data/postmortems examples/new_postmortems".
# Against the Docker Chroma: CHROMA_HOST=127.0.0.1 CHROMA_PORT=8001 make ingest ..., then docker compose restart app.
INGEST_PATHS ?= data/postmortems

ingest:  ## Add new and changed incidents to the index without a rebuild; keeps incidents not in INGEST_PATHS
	$(PYTHON) -m pmrag.ingest $(INGEST_PATHS)

ingest-prune:  ## Like ingest, and also remove indexed incidents that are not in INGEST_PATHS
	$(PYTHON) -m pmrag.ingest --prune $(INGEST_PATHS)

ingest-verify:  ## Incremental ingestion vs full rebuild with the real models, in memory (writes reports/ingest_equivalence.md)
	$(PYTHON) -m pmrag.ingest verify

eval-retrieval:  ## Score dense retrieval on the golden set and write results/retrieval/golden_dense.json
	$(PYTHON) -m pmrag.evaluate retrieval --method dense

judge-calibration:  ## Measure LLM-judge agreement with the hand-labelled claims (calls Ollama)
	$(PYTHON) -m pmrag.evaluate judge-calibration

smoke-generation:  ## Answer and judge the first 3 golden questions; writes nothing (calls Ollama)
	$(PYTHON) -m pmrag.evaluate generation --method dense --limit 3

eval-generation:  ## Answer and judge every golden question with dense retrieval (calls Ollama, slow)
	$(PYTHON) -m pmrag.evaluate generation --method dense

compare:  ## Evaluate all retrieval methods on the golden set and write reports/compare_golden.md
	$(PYTHON) -m pmrag.evaluate compare

diagnose:  ## Threshold, truncation, incident-level and label-audit diagnostics from committed results (no models)
	$(PYTHON) -m pmrag.diagnose

judge-audit-sheet:  ## Sample 40 judged claims from the committed generation results into a blind review sheet
	$(PYTHON) -m pmrag.judge_audit sheet

judge-audit-score:  ## Compare the filled judge audit sheet with the judge's verdicts
	$(PYTHON) -m pmrag.judge_audit score

eval-generation-incidents:  ## Generation evaluation giving the LLM the top 2 whole incidents (calls Ollama, slow)
	$(PYTHON) -m pmrag.evaluate generation --method dense --context incidents

holdout-retrieval:  ## ONE-TIME final check: all retrieval methods on the holdout set (writes reports/compare_holdout.md)
	$(PYTHON) -m pmrag.evaluate compare --set holdout --final

holdout-generation:  ## ONE-TIME final check: generation on the holdout set with both context modes (calls Ollama)
	$(PYTHON) -m pmrag.evaluate generation --method dense --set holdout --final
	$(PYTHON) -m pmrag.evaluate generation --method dense --set holdout --final --context incidents

baseline:  ## Write eval/baseline.json from the committed golden-set results (deliberate step, commit it)
	$(PYTHON) -m pmrag.gates baseline

gate:  ## Regression gates: live retrieval + replayed generation against eval/baseline.json (needs `make index`)
	$(PYTHON) -m pytest -m gate -v -rP

ci:  ## What CI runs, in order (hygiene --ci: no local git config on the runner)
	$(PYTHON) scripts/check_hygiene.py --ci
	$(PYTHON) -m pytest -m "not llm and not gate"
	$(PYTHON) -m pmrag.index
	$(PYTHON) -m pytest -m gate -v -rP

thresholds:  ## Derive eval/alert_thresholds.json from the golden run of the served configuration
	$(PYTHON) -m pmrag.monitor thresholds

serve:  ## Run the API locally on :8080 (uses chroma_db/ and .env; Ollama must be running)
	$(PYTHON) -m uvicorn pmrag.api:app --host 127.0.0.1 --port 8080

up:  ## Build and start the API and Chroma containers in the background
	docker compose up -d --build

down:  ## Stop the containers (the Chroma volume is kept)
	docker compose down

logs:  ## Follow the API container's JSON logs
	docker compose logs -f app

smoke:  ## Health, readiness, one answerable and one unanswerable question, metrics, auth check
	$(PYTHON) scripts/api_smoke.py

probe:  ## Retrieval latency inside the running service (POST /search), back to back and with gaps
	$(PYTHON) scripts/latency_probe.py

calibrate:  ## Send the 30 golden questions through the running Docker service; writes results/service/calibration_docker.json
	$(PYTHON) scripts/calibrate_service.py --env docker

thresholds-service:  ## Alert thresholds from the Docker calibration run (the deployment compared with itself)
	$(PYTHON) -m pmrag.monitor thresholds --from results/service/calibration_docker.json

faults:  ## Fault injection on the Docker deployment: control run + 5 faults (~30 min); writes reports/fault_injection.md
	$(PYTHON) scripts/fault_inject.py

eval-filters:  ## Retrieval with and without the metadata filters in eval/filter_set.yaml (no LLM, a few minutes)
	$(PYTHON) -m pmrag.evaluate filters
