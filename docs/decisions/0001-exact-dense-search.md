# 0001: Make dense search exact and gate it against brute force

Status: Accepted
Date: 2026-12-13
Owner: zn920904
Live from: 2026-12-13

## Context
Written after the fact on 2026-12-16, from commit b402231 and the reports of that day; it records only what was known then. Chroma's default HNSW settings (search_ef 10) make dense search approximate. A check against brute-force cosine similarity found that on the golden set 8 of 30 questions missed at least one true top-20 chunk (11 chunks in all), and results could differ between two builds of the same index. Every retrieval comparison and regression gate in this project assumes the index returns the true nearest chunks.

## Options
1. Keep Chroma's default HNSW settings. Fastest queries, but results are approximate and can change between builds.
2. Raise search_ef and construction_ef to 200 and check the result against brute force in CI. Exact at this corpus size, at a small query cost.
3. Skip the vector database and compute cosine similarity over all chunks in numpy. Exact by construction, but loses Chroma's filtering and the shared index the Docker deployment uses.

## Decision
Option 2. The collection is created with hnsw:search_ef and hnsw:construction_ef set to 200, and a gate (test_dense_search_is_exact) compares the dense top 20 with brute-force cosine for all 30 golden questions on every CI run. A chunk counts as missing only if its similarity beats the weakest returned chunk by more than 1e-6, so exact ties do not fail the gate. Committed results that depend on dense search were re-measured.

## Consequences
- Good: two builds of the same index give the same results, so the regression gates measure the code, not the index.
- Good: re-measuring changed dense MRR from 0.286 to 0.289 and re-rank Recall@4 from 0.427 to 0.448; the other methods were unchanged.
- Bad: with 223 chunks, ef 200 is close to exhaustive search; at a much larger corpus it costs latency, and the gate would have to sample.
- Bad: every result produced before the fix had to be re-measured, including one documented rerun of the holdout set.

## How we will know
- golden questions missing a true top-20 chunk: at most 0
- dense Recall@4 drop below the baseline: at most 0.05

## Revisit if
- the corpus grows past 10 times its current 223 chunks: measure latency and recall against brute force before keeping ef 200
- the gate fails on a question whose scores are not tied: treat it as an index bug, not as noise

## Review
No outside review: this is a solo project. The objection came from a measurement: an exactness check, written to rule out flaky gates, found the misses.

## Result
- Measured: After the change, 0 of 30 golden questions miss a true top-20 chunk, and the exactness gate runs in CI on every push.
- Learned: check a vector store's defaults against brute force before trusting any comparison built on it.
