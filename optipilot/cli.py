"""
Command line entry point.

    python -m optipilot.cli "I have 3 warehouses ..."
    python -m optipilot.cli --file problem.txt --mode repair --show-code
"""

from __future__ import annotations

import argparse
import sys

from optipilot.llm import DEFAULT_MODEL, Conversation
from optipilot.pilot import MODES, solve_problem


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Turn a plain-English problem into a solved optimization model.")
    ap.add_argument("problem", nargs="?", help="problem statement (or use --file)")
    ap.add_argument("--file", help="read the problem statement from a file")
    ap.add_argument("--mode", choices=MODES, default="review")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--show-code", action="store_true")
    args = ap.parse_args(argv)

    text = open(args.file).read() if args.file else args.problem
    if not text:
        ap.error("give a problem statement or --file")

    conv = Conversation(model=args.model, effort=args.effort)
    res = solve_problem(text, mode=args.mode, conv=conv)

    for i, step in enumerate(res.steps, 1):
        r = step.result
        outcome = f"{r.status}, objective {r.objective}" if r.ok else "error"
        print(f"[{i}] {step.kind:<8} -> {outcome}")
    if res.error:
        print(f"stopped: {res.error}", file=sys.stderr)
    if res.final is None:
        return 1

    print("\nFormulation:\n" + res.final.formulation)
    r = res.final.result
    if r.optimal:
        print(f"\nOptimal objective: {r.objective}")
        nonzero = {k: v for k, v in r.solution.items() if not (isinstance(v, float) and abs(v) < 1e-9)}
        print("Decision values (non-zero):")
        for k, v in nonzero.items():
            print(f"  {k} = {v}")
    else:
        print("\nNo optimal solution found.\n" + r.feedback())
    if args.show_code:
        print("\nCode:\n" + res.final.code)
    cost = conv.usage.cost_usd(conv.model)
    print(f"\n{conv.usage.calls} API calls, {conv.usage.input_tokens} input / "
          f"{conv.usage.output_tokens} output tokens"
          + (f", about ${cost:.3f}" if cost is not None else ""))
    return 0 if r.optimal else 1


if __name__ == "__main__":
    sys.exit(main())
