import os

from bench.generators import FAMILIES, build
from optipilot.llm import Usage
from optipilot.pilot import solve_problem
from optipilot.sandbox import matches, run_code

GOOD = """
import pulp
def solve():
    p = pulp.LpProblem("t", pulp.LpMaximize)
    x = pulp.LpVariable("x", 0, 10, cat="Integer")
    p += x
    p += x <= 7.5
    p.solve(pulp.PULP_CBC_CMD(msg=0))
    return {"status": pulp.LpStatus[p.status], "objective": pulp.value(p.objective),
            "solution": {"x": x.value()}}
"""
WRONG = GOOD.replace("x <= 7.5", "x <= 5")          # solves, but to the wrong optimum
INFEASIBLE = GOOD.replace("x <= 7.5", "x >= 20")
BROKEN = GOOD.replace("def solve", "def solv")


# ── sandbox ──────────────────────────────────────────────────────────────────

def test_runs_valid_model():
    r = run_code(GOOD)
    assert r.optimal and r.objective == 7.0 and r.solution["x"] == 7.0


def test_reports_infeasible_and_errors():
    assert run_code(INFEASIBLE).status == "Infeasible"
    r = run_code(BROKEN)
    assert not r.ok and "solve()" in r.error


def test_timeout():
    r = run_code("def solve():\n    while True: pass\n", timeout=2)
    assert not r.ok and "Timed out" in r.error


def test_child_process_gets_no_secrets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    code = ('import os\ndef solve():\n    return {"status": "Optimal", "objective": 0,'
            ' "solution": {"key": os.environ.get("ANTHROPIC_API_KEY", "absent")}}\n')
    assert run_code(code).solution["key"] == "absent"


def test_matches_tolerance():
    assert matches(100.00001, 100.0) and not matches(101, 100) and not matches(None, 1)


# ── benchmark ────────────────────────────────────────────────────────────────

def test_benchmark_is_deterministic_and_complete():
    a, b = build(), build()
    assert len(a) == 4 * len(FAMILIES)
    assert [p.optimal_objective for p in a] == [p.optimal_objective for p in b]
    assert len({p.id for p in a}) == len(a)


def test_committed_benchmark_matches_generators():
    import json
    path = os.path.join(os.path.dirname(__file__), "..", "bench", "problems.jsonl")
    with open(path) as f:
        committed = [json.loads(l) for l in f]
    assert [p["optimal_objective"] for p in committed] == [p.optimal_objective for p in build()]


# ── workflow, with a scripted stand-in for Claude ────────────────────────────

class FakeConversation:
    model = "fake"

    def __init__(self, codes):
        self.codes = list(codes)
        self.prompts = []
        self.usage = Usage()

    def ask(self, prompt):
        self.prompts.append(prompt)
        return {"formulation": "max x s.t. x <= 7.5", "code": self.codes.pop(0)}


def test_single_mode_makes_one_call():
    conv = FakeConversation([BROKEN])
    res = solve_problem("p", mode="single", conv=conv)
    assert len(res.steps) == 1 and res.objective is None


def test_repair_feeds_back_solver_errors():
    conv = FakeConversation([BROKEN, INFEASIBLE, GOOD])
    res = solve_problem("p", mode="repair", conv=conv)
    assert [s.kind for s in res.steps] == ["generate", "repair", "repair"]
    assert res.objective == 7.0
    assert "raised an error" in conv.prompts[1] and "Infeasible" in conv.prompts[2]


def test_repair_respects_attempt_limit():
    conv = FakeConversation([BROKEN] * 5)
    res = solve_problem("p", mode="repair", max_attempts=3, conv=conv)
    assert len(res.steps) == 3 and res.objective is None


def test_review_can_revise_a_wrong_answer():
    conv = FakeConversation([WRONG, GOOD])
    res = solve_problem("p", mode="review", conv=conv)
    assert [s.kind for s in res.steps] == ["generate", "review"]
    assert res.objective == 7.0


def test_review_that_breaks_the_model_keeps_the_earlier_answer():
    conv = FakeConversation([GOOD, BROKEN, BROKEN])
    res = solve_problem("p", mode="review", conv=conv)
    assert [s.kind for s in res.steps] == ["generate", "review", "repair"]
    assert res.objective == 7.0 and res.final.kind == "generate"


def test_api_failure_is_reported_not_raised():
    class Failing(FakeConversation):
        def ask(self, prompt):
            raise RuntimeError("network down")
    res = solve_problem("p", conv=Failing([]))
    assert res.error == "RuntimeError: network down" and res.final is None


# ── hard tier ────────────────────────────────────────────────────────────────

def test_hard_tier_is_deterministic_and_matches_committed_file():
    import json
    from bench.hard_generators import HARD_FAMILIES, build_hard
    a = build_hard()
    assert len(a) == 3 * len(HARD_FAMILIES)
    assert [p.optimal_objective for p in a] == [p.optimal_objective for p in build_hard()]
    path = os.path.join(os.path.dirname(__file__), "..", "bench", "problems_hard.jsonl")
    with open(path) as f:
        committed = [json.loads(l) for l in f]
    assert [p["optimal_objective"] for p in committed] == [p.optimal_objective for p in a]


# ── analysis (hand-made sample rows, not benchmark results) ──────────────────

def _row(id, mode, correct, first, run="r1", model="m", cost=0.01, steps=("generate",)):
    return {"run": run, "set": "standard", "model": model, "effort": "high", "mode": mode,
            "id": id, "family": id.split("-")[0], "truth": 1.0, "objective": 1.0 if correct else 2.0,
            "correct": correct, "first_try_correct": first, "steps": list(steps), "error": None,
            "input_tokens": 10, "output_tokens": 10, "cost_usd": cost, "seconds": 1.0}


def test_analysis_counts_rescues_and_keeps_latest_run():
    from bench.analyze import LEADERBOARD, RESCUES, build_db
    rows = [
        _row("a-1", "single", False, False),
        _row("a-1", "repair", True, False, steps=("generate", "repair")),   # rescued
        _row("b-1", "repair", False, True),                                  # broken
        _row("b-1", "repair", True, True, run="r2"),                         # newer run wins
    ]
    con = build_db(rows)
    lb = {r[3]: r for r in con.execute(LEADERBOARD).fetchall()}
    assert lb["repair"][4:6] == (2, 2)          # 2 problems, 2 solved (latest b-1 run)
    assert lb["single"][5] == 0
    rescued, broken, wrong_first = con.execute(RESCUES).fetchall()[0][3:]
    assert (rescued, broken, wrong_first) == (1, 0, 1)
