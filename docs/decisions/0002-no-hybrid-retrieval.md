# 0002: Do not serve hybrid BM25 + dense retrieval

Status: Rejected
Date: 2026-12-13
Owner: zn920904
Live from: not shipped

## Context
Written after the fact on 2026-12-16, from commit 54cf1e8 and reports/compare_golden.md; it records only what was known then. Dense retrieval reached Recall@4 0.354 on the 24 answerable golden questions, and BM25 alone reached 0.375. Fusing keyword and vector search is common advice for retrieval, so hybrid search was the expected next step.

## Options
1. Keep serving dense retrieval. No change, Recall@4 0.354.
2. Hybrid: reciprocal-rank fusion of dense and BM25 results. Recall@4 0.323, below dense.
3. Weighted hybrid: the same fusion with a weight on each list. Recall@4 0.344, still below dense.
4. Cross-encoder re-ranking of the dense top 20. Recall@4 0.448, at 4.7 times the dense latency (150 ms against 31.6 ms).

## Decision
Option 1: dense stays the served method, and both hybrid variants are rejected. Re-ranking was the best method on both sets but is not served yet: every answer-quality run was made with dense retrieval, and serving re-ranking first needs a generation run of its own and new alert thresholds.

## Consequences
- Good: no extra fusion code path or tuning weight in the served pipeline.
- Good: the negative result is recorded, so the next person does not add hybrid search on general advice.
- Bad: the served configuration leaves re-ranking's Recall@4 gain (0.354 to 0.448) unused.
- Bad: BM25 was better than dense on some question types (change-risk 0.833 against 0.667); plain fusion lost that gain, and weighted fusion kept it but lost more on others.

## How we will know
- Recall@4 gain over dense needed to serve a method: at least 0.05

## Revisit if
- a generation run with re-ranking reaches a correctness of at least the served configuration's 0.493: propose serving re-ranking in a new record
- the corpus gains many exact identifiers such as error codes or hostnames, where keyword search should help: re-measure hybrid

## Result
- Measured: The holdout set, run once afterwards, confirmed it: hybrid tied dense at Recall@4 0.20, weighted hybrid reached 0.25 and re-ranking 0.50.
- Learned: measure general advice on your own data before adopting it; here the fusion diluted the better list instead of adding to it.
