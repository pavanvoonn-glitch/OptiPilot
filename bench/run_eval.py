"""
Score OptiPilot modes against the benchmark.

    python bench/run_eval.py --modes single repair review --limit 5

A problem counts as solved when the final model is Optimal and its objective
matches the reference optimum (relative tolerance 1e-4). Results are written
to bench/results/<timestamp>/ as per-problem JSONL plus a Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from optipilot.llm import DEFAULT_MODEL, Conversation  # noqa: E402
from optipilot.pilot import MODES, solve_problem  # noqa: E402
from optipilot.sandbox import matches  # noqa: E402

PROBLEM_SETS = {
    "standard": os.path.join(ROOT, "bench", "problems.jsonl"),
    "hard": os.path.join(ROOT, "bench", "problems_hard.jsonl"),
}


def load(limit: int | None, families: list[str] | None, problem_set: str = "standard") -> list[dict]:
    with open(PROBLEM_SETS[problem_set]) as f:
        probs = [json.loads(l) for l in f]
    if families:
        probs = [p for p in probs if p["family"] in families]
    if limit:
        # spread the limit across families instead of taking the first family only
        by_fam = defaultdict(list)
        for p in probs:
            by_fam[p["family"]].append(p)
        picked, i = [], 0
        while len(picked) < limit and any(by_fam.values()):
            fam = list(by_fam)[i % len(by_fam)]
            if by_fam[fam]:
                picked.append(by_fam[fam].pop(0))
            i += 1
        probs = picked
    return probs


def run_one(problem: dict, mode: str, model: str, effort: str, problem_set: str = "standard") -> dict:
    conv = Conversation(model=model, effort=effort)
    t0 = time.time()
    res = solve_problem(problem["text"], mode=mode, conv=conv)
    first = res.steps[0].result if res.steps else None
    return {
        "id": problem["id"], "family": problem["family"], "mode": mode,
        "model": model, "effort": effort, "set": problem_set,
        "truth": problem["optimal_objective"], "objective": res.objective,
        "correct": matches(res.objective, problem["optimal_objective"]),
        "first_try_correct": bool(first and first.optimal
                                  and matches(first.objective, problem["optimal_objective"])),
        "steps": [s.kind for s in res.steps],
        "error": res.error,
        "input_tokens": conv.usage.input_tokens, "output_tokens": conv.usage.output_tokens,
        "cost_usd": conv.usage.cost_usd(model), "seconds": round(time.time() - t0, 1),
        "final_code": res.final.code if res.final else None,
    }


def summarize(rows: list[dict], model: str, effort: str, problem_set: str = "standard") -> str:
    lines = [f"# OptiPilot benchmark results\n",
             f"Set `{problem_set}`, model `{model}`, effort `{effort}`, {len({r['id'] for r in rows})} problems.\n",
             "| Mode | Solved | Accuracy | Avg API calls | Cost (USD) |",
             "|---|---|---|---|---|"]
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        ok = sum(r["correct"] for r in rs)
        cost = sum(r["cost_usd"] or 0 for r in rs)
        calls = sum(len(r["steps"]) for r in rs) / len(rs)
        lines.append(f"| {mode} | {ok}/{len(rs)} | {ok / len(rs):.0%} | {calls:.2f} | {cost:.2f} |")

    lines += ["\n## By family\n", "| Family | " + " | ".join(m for m in MODES if any(r["mode"] == m for r in rows)) + " |",
              "|---" * (1 + len({r['mode'] for r in rows})) + "|"]
    for fam in sorted({r["family"] for r in rows}):
        cells = []
        for mode in MODES:
            rs = [r for r in rows if r["mode"] == mode and r["family"] == fam]
            if rs:
                cells.append(f"{sum(r['correct'] for r in rs)}/{len(rs)}")
        lines.append(f"| {fam} | " + " | ".join(cells) + " |")

    failures = [r for r in rows if not r["correct"]]
    if failures:
        lines += ["\n## Failures\n"]
        for r in failures:
            why = r["error"] or f"objective {r['objective']} vs optimum {r['truth']}"
            lines.append(f"- `{r['id']}` ({r['mode']}): {why}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="problem_set", choices=list(PROBLEM_SETS), default="standard")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--limit", type=int, help="number of problems (spread across families)")
    ap.add_argument("--families", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    problems = load(args.limit, args.families, args.problem_set)
    jobs = [(p, m) for m in args.modes for p in problems]
    print(f"[{args.problem_set}] {len(problems)} problems x {len(args.modes)} modes = {len(jobs)} runs on {args.model}")

    out_dir = os.path.join(ROOT, "bench", "results", f"{time.strftime('%Y%m%d-%H%M%S')}-{args.problem_set}-{args.model}")
    os.makedirs(out_dir)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, \
            open(os.path.join(out_dir, "runs.jsonl"), "w") as f:
        futures = [pool.submit(run_one, p, m, args.model, args.effort, args.problem_set) for p, m in jobs]
        for fut in futures:
            row = fut.result()
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            mark = "OK " if row["correct"] else "BAD"
            print(f"{mark} {row['mode']:<7} {row['id']:<26} steps={','.join(row['steps'])}")

    summary = summarize(rows, args.model, args.effort, args.problem_set)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(summary)
    print("\n" + summary + f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
