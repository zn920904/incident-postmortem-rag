"""Record SHA-256 fingerprints of the frozen evaluation sets in eval/frozen.json.

Run only when a change to an evaluation set is intended, and record the reason in
eval/CHANGELOG.md in the same commit. tests/test_eval_sets.py fails whenever a set no
longer matches its fingerprint.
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


if __name__ == "__main__":
    main()
