# Label audit result (golden set)

## Procedure

1. `python -m pmrag.diagnose` listed 18 candidate sections over 9 questions: unlabelled sections
   of a labelled incident whose coverage of the expected answer's key terms is at least that of
   the least-covered labelled section.
2. Reviewer A (the assistant that wrote the golden set) recorded verdicts first and published only
   the SHA-256 of the file. The file is `label_audit_reviewer_a.txt`;
   `shasum -a 256 reports/label_audit_reviewer_a.txt` prints
   `e213e8cdacdab797bbc9443ef95908d31830a20b5ca839468f713bafe047e54f`.
3. Reviewer B (the project owner) filled `label_audit_review.md` without seeing A's verdicts.
4. Rule fixed in advance: a label changes only if both reviewers answer `yes`.

## Outcome

| | Reviewer B yes | Reviewer B no |
|---|---|---|
| Reviewer A yes | 0 | 4 |
| Reviewer A no | 0 | 14 |

- Raw agreement 14/18 (0.78). Cohen's kappa is 0.0: reviewer B answered `no` to every candidate,
  so kappa cannot exceed chance by construction.
- **No label was changed.** The frozen golden set is unchanged (`eval/frozen.json` still matches).

## Disagreements

| Candidate | A | B | Cause |
|---|---|---|---|
| G-15 `PM-006#summary` | yes | no | Rule interpretation. The expected answer covers two incidents. A applied the rule to the facts about the section's own incident (as stated in A's file); B applied it to the whole answer, as the review sheet's text reads, and noted only the other incident as missing. |
| G-16 `PM-027#summary` | yes | no | Same interpretation difference. |
| G-22 `PM-013#lessons-learned` | yes | no | Substantive: B found that the section does not state that the retried operation was an email send. |
| G-22 `PM-013#summary` | yes | no | Substantive: B found no explicit non-idempotent retry or missing deduplication ID. |

## What the audit shows

- No candidate was confirmed as a missing label, so no mislabelled golden-set item was found.
- The review rule was ambiguous for questions whose answer spans several incidents. This is
  recorded here rather than resolved after the fact; a future audit should state the
  per-incident rule in the review sheet itself.
- Summaries often restate part of the root cause or fix (G-03, G-05, G-15, G-16). Together with
  the diagnostics (dense retrieval: incident-level hit@4 0.958 against section-level hit@4 0.500),
  this means section-level recall understates how often retrieval finds the right incident.
  Section-level labels stay the primary metric; the incident-level number is reported next to it.
