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
