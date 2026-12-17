# 0004: Leave refusals to the prompt instead of a retrieval-score threshold

Status: Accepted
Date: 2026-12-13
Owner: zn920904
Live from: 2026-12-13

## Context
Written after the fact on 2026-12-16, from commit 9462f6a and reports/diagnose_golden.md; it records only what was known then. Engineers will ask about incidents that never happened, and an invented answer is worse than none. 6 of the 30 golden questions cannot be answered from the corpus. The prompt already told the model to reply with a fixed sentence when the context has no answer. The question was whether to also refuse before calling the model, when the top dense score is low. The top dense score ranks answerable above unanswerable questions well overall (AUC 0.944), but the highest-scoring unanswerable question scored 0.575, and 8 of 24 answerable questions scored at or below it.

## Options
1. Keep refusal in the prompt only: the model replies with the fixed sentence when the context has no answer. Depends on the model following the instruction.
2. Refuse before generation when the top dense score is below a threshold. Saves an LLM call, but a threshold that rejects every unanswerable question would also reject a third of the answerable ones (it keeps 67%).
3. The same threshold on the re-ranker's score. Separates better (AUC 0.965) but still rejects 12% of answerable questions, and adds the re-ranker's latency to every request.

## Decision
Option 1. The top retrieval score is still logged on every request and monitored: the low-top-score alert fires when the median of the last 20 requests falls below 0.47, the 5th percentile of answerable golden questions.

## Consequences
- Good: no answerable question is blocked by a fixed cutoff; the served configuration refused all 6 unanswerable golden questions and wrongly refused none of the answerable ones.
- Bad: refusals depend on the model following the prompt, so a different model or prompt must be re-measured before it is served.
- Bad: an unanswerable question still costs a full LLM call, typically 20 to 50 seconds, before it is refused.

## How we will know
- golden negatives correctly refused: at least 5
- golden answerable questions wrongly refused: at most 1
- refusal rate over the last 20 service requests: at most 0.4683

## Revisit if
- the generator model or the prompt changes: re-run both golden generation evaluations before serving it
- the refusal-rate alert fires: read the refused questions before changing anything

## For on-call managers
When the post-mortems do not cover a question, the service says "I could not find this in the post-mortems." rather than guessing. We tried deciding this from how closely the best document matched the question, but at the setting that stopped every made-up answer, it also refused one real question in three. So the model decides, after reading the closest incidents, and it got all 6 of our test questions about incidents that never happened right. The cost is a short wait, about half a minute, before a refusal.

## Review
No outside review: this is a solo project. The objection came from the diagnostics: the threshold that looked obvious failed on a third of the answerable questions.

## Result
- Measured: On the holdout set, the served configuration refused both unanswerable questions and wrongly refused none of the 10 answerable ones.
- Learned: a score that ranks well (high AUC) can still make a poor cutoff; check the overlap at the threshold, not only the average separation.
