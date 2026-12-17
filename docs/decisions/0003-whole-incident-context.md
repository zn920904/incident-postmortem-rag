# 0003: Give the model the top 2 whole incidents, not the top 4 sections

Status: Accepted
Date: 2026-12-13
Owner: zn920904
Live from: 2026-12-13

## Context
Written after the fact on 2026-12-16, from commit b1ec29b and the golden-set generation results; it records only what was known then. With the top 4 sections as context, answers on the golden set scored correctness 0.435 and faithfulness 0.803, with 1 answerable question wrongly refused. The diagnostics showed why: dense retrieval puts a section of a relevant incident in the top 4 for 23 of 24 answerable questions, but a labelled section for only 12. The right incident is usually found; the right section of it often is not.

## Options
1. Keep giving the model the top 4 sections. Smallest context, but the answer is often in a section ranked just below the cut-off.
2. Give the model more sections (K of 6 or 8). Recall rises from 0.354 at K 4 to 0.604 at K 6, but the extra sections may come from any incident, not only the right one.
3. Rank with dense retrieval as before, then give the model every section of the 2 highest-ranked incidents. Uses the incident-level accuracy, at the price of a longer prompt.

## Decision
Option 3. Retrieval still ranks chunks with dense search; the two incidents with the highest-ranked chunks go to the model whole, 14 sections in all. The choice was made on the golden set; the holdout set was run once afterwards in both modes, and the served configuration (CONTEXT_MODE=incidents) and the alert thresholds were measured with it.

## Consequences
- Good: on the golden set, correctness rose from 0.435 to 0.493 and false refusals fell from 1 to 0, with faithfulness unchanged (0.803 and 0.802).
- Bad: invalid citations on the golden set rose from 2 to 10: with more sections in view, the model cites section IDs that were not in its context more often.
- Bad: a longer prompt; on the holdout set the median generation time rose from 23.2 s to 35.4 s.
- Bad: a question about a pattern across many incidents can only see two of them.

## How we will know
- golden correctness mean: at least 0.4429
- golden negatives correctly refused: at least 5
- golden answerable questions wrongly refused: at most 1
- golden invalid citations: at most 13

## Revisit if
- the invalid-citation alert in the service fires: read the cited IDs and decide whether the prompt or the context format is at fault
- re-ranking is served (record 0002): re-measure both context modes with it

## Review
No outside review: this is a solo project. The objection came from the data: the incident-level diagnostic showed the section-level misses were mostly the right incident with the wrong section.

## Result
- Measured: On the holdout set, run once after the decision, whole incidents raised correctness from 0.396 to 0.549 and faithfulness from 0.772 to 0.983, cut invalid citations from 5 to 0 and refused both unanswerable questions instead of 1.
- Learned: diagnose at more than one level; section-level recall alone pointed at retrieval, while the incident-level view showed the cheaper fix was the context.
