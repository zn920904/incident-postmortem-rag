# Evaluation set changelog

Every change to a frozen evaluation set is recorded here with its evidence.

## Initial version

Golden set (30 questions), holdout set (12 questions) and judge calibration set
(40 claims) written from the corpus and committed before any retrieval code.

## Label audit (golden set), no change

18 candidate sections over 9 questions were reviewed independently by two reviewers against a
rule fixed in advance (change a label only if both answer yes). No candidate received two yes
verdicts, so no label changed and the fingerprints in frozen.json are unchanged. Details and
disagreements: reports/label_audit_result.md.

## Holdout set evaluated (final, once)

The holdout set was evaluated once, after all design choices were fixed on the golden set
(commit b1ec29b): all six retrieval methods and generation in both context modes. It must not
be used for further tuning. Results: reports/compare_holdout.md and results/*/holdout_*.json.

## Exact dense search (index fix, re-measured)

Chroma's default HNSW settings (search_ef=10) made dense search approximate: on the golden set
8 of 30 questions missed at least one true top-20 chunk (11 chunks in all), and results could
differ between index builds. The index now uses search_ef=200 and construction_ef=200, and dense
search matches brute-force cosine on all 30 questions; a CI gate checks this on every run.
Golden retrieval was re-measured: dense MRR 0.286 -> 0.289 and rerank Recall@4 0.427 -> 0.448;
the other methods were unchanged. Of the four generation results only golden_dense had a question
whose context changed (G-27), so that run was repeated in full and the other three were kept.
The holdout retrieval comparison was re-run once on the fixed index because the system under
test changed; no setting was chosen from it.

## Filter set added (metadata-filter evaluation)

eval/filter_set.yaml adds a filter to 16 golden questions, by a fixed rule written before any
filtered run: the 14 debugging questions filter by the first service listed for their relevant
incident (the service an on-call engineer is paged for), and the two history questions by the
service they name. Golden questions and labels are unchanged. Frozen in eval/frozen.json.

## Frozen corpus fingerprint (incremental ingestion)

No evaluation set changed. eval/corpus.json now records the SHA-256 of each of the 30 incidents in
data/postmortems that the sets are labelled against (written by `make freeze`). Incidents can be
added to an index with `python -m pmrag.ingest`; evaluations and regression gates refuse any index
whose incidents differ from this record, so an ingested incident cannot shift a committed number.
