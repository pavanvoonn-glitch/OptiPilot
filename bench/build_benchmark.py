"""Generate bench/problems.jsonl with ground-truth optimal objectives."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.generators import build  # noqa: E402
from bench.hard_generators import build_hard  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"problems.jsonl": build, "problems_hard.jsonl": build_hard}


def main() -> None:
    for name, builder in SETS.items():
        problems = builder()
        out = os.path.join(HERE, name)
        with open(out, "w") as f:
            for p in problems:
                f.write(json.dumps(asdict(p)) + "\n")
        print(f"wrote {len(problems)} problems to {out}")


if __name__ == "__main__":
    main()
