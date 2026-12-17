# Decision records

One record per decision that was expensive to undo or that someone could reasonably ask
"why?" about. Each gives the context with a measured number, the options including
keeping things as they were, the decision, its good and bad consequences, the targets it
is held to, and what would reopen it.

These records were written after the fact, from the commits and reports of the day each
decision was made, and say so. Their targets are the regression gates and alert
thresholds the project enforces now. A decision that changes gets a new record; an old
record is marked superseded, never rewritten.

| Record | Decision | Status | Commit |
|---|---|---|---|
| [0001](0001-exact-dense-search.md) | Make dense search exact and gate it against brute force | Accepted | b402231 |
| [0002](0002-no-hybrid-retrieval.md) | Do not serve hybrid BM25 + dense retrieval | Rejected | 54cf1e8 |
| [0003](0003-whole-incident-context.md) | Give the model the top 2 whole incidents, not the top 4 sections | Accepted | b1ec29b |
| [0004](0004-refusal-in-the-prompt.md) | Leave refusals to the prompt instead of a retrieval-score threshold | Accepted | 9462f6a |
| [0005](0005-refuse-mismatched-embedding-model.md) | Refuse to serve an index built with another embedding model | Accepted | d3d1b80 |
| [0006](0006-thresholds-from-the-deployment.md) | Derive alert thresholds from the deployment itself | Accepted | 1a939f2 |
