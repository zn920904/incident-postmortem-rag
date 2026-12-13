# Evaluation sets

These files are written and committed **before any retrieval or generation code
exists**, so the questions and labels cannot be shaped by what the system happens to
retrieve. Their commit is the reference point for every reported number.

| File | Purpose | Size |
|---|---|---|
| `golden_set.yaml` | Measure and compare retrieval and generation | 30 questions (24 answerable, 6 negative) |
| `holdout_set.yaml` | Evaluated once at the end; never used for tuning | 12 questions (10 answerable, 2 negative) |
| `judge_calibration.yaml` | Hand-labelled claims to measure LLM-judge agreement | 40 claims (22 supported, 18 not) |

## Question design

Questions follow how engineers use a post-mortem knowledge base:

| `use_case` | Example |
|---|---|
| `debug-symptom` | "Pods keep getting OOMKilled but there is no OutOfMemoryError" |
| `debug-error` | An error message pasted from logs |
| `pattern` | "Which incidents were caused by retrying a non-idempotent call?" |
| `open-actions` | "Which follow-ups from incident X are still open?" |
| `change-risk` | "Has raising a DNS TTL caused problems before?" |
| `history` | "What incidents has the orders database had?" |
| `negative` | Near-domain questions the corpus cannot answer |

## Labelling rules

1. `relevant_sections` is the **minimal set of sections an engineer must read** to give
   `expected_answer`, written as section IDs (`PM-014#root-cause`). Labels were written
   from the documents, not from retrieval results.
2. Every fact in `expected_answer` must be stated in a labelled section. A test enforces
   this for numbers: any number in an answer that does not occur in the labelled
   sections fails the build.
3. Negative questions have an empty label list and an answer saying the corpus has no
   such incident.
4. Retrieval is scored at section level after de-duplicating chunks, so labels do not
   depend on chunk size.

## Freeze policy

`frozen.json` holds SHA-256 fingerprints of the three files, and a test fails if any
file changes. A change is allowed only when a label is shown to be wrong (for example,
an audit finds the answer in a section that was not labelled). It must:

1. update the file and run `python scripts/freeze_eval_sets.py`,
2. add an entry to `CHANGELOG.md` with the evidence,
3. be committed on its own, separate from any code change.

The holdout set is not loaded by any tuning script; only the final evaluation reads it.
