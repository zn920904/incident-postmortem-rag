"""Record SHA-256 fingerprints of the frozen evaluation sets in eval/frozen.json.

Run only when a change to an evaluation set is intended, and record the reason in
eval/CHANGELOG.md in the same commit. tests/test_eval_sets.py fails whenever a set no
longer matches its fingerprint.

It also records the corpus the sets are labelled against (eval/corpus.json: one hash per
incident in data/postmortems). Evaluations and regression gates refuse an index that holds
anything else, e.g. incidents added with `python -m pmrag.ingest`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "eval"
FROZEN_FILES = ("golden_set.yaml", "holdout_set.yaml", "judge_calibration.yaml", "filter_set.yaml")


def main() -> None:
    fingerprints = {name: hashlib.sha256((EVAL / name).read_bytes()).hexdigest() for name in FROZEN_FILES}
    (EVAL / "frozen.json").write_text(json.dumps(fingerprints, indent=2) + "\n")
    for name, digest in fingerprints.items():
        print(f"{name:<26}{digest[:16]}")

    import sys

    sys.path.insert(0, str(EVAL.parent))
    from pmrag.config import Settings
    from pmrag.ingest import write_frozen_corpus

    corpus = write_frozen_corpus(Settings.from_env({}).data_dir)
    print(f"{'corpus (' + str(corpus['documents']) + ' incidents)':<26}{corpus['fingerprint'][:16]}")


if __name__ == "__main__":
    main()
