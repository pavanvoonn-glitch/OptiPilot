"""Generate bench/problems.jsonl with ground-truth optimal objectives."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.generators import build  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "problems.jsonl")


def main() -> None:
    problems = build()
    with open(OUT, "w") as f:
        for p in problems:
            f.write(json.dumps(asdict(p)) + "\n")
    print(f"wrote {len(problems)} problems to {OUT}")


if __name__ == "__main__":
    main()
