# OptiPilot

**Describe a business problem in plain English. Get back a solved optimization model.**

OptiPilot uses Claude to turn a problem statement ("3 warehouses, 5 stores, minimize
shipping cost, trucks carry 20 tonnes...") into a Mixed Integer Linear Program, runs it
with the CBC solver, and repairs its own model using solver feedback. A built-in
benchmark of 40 problems with known optimal answers measures how often it is right.

```bash
python -m optipilot.cli --file examples/fuel.txt --show-code
```

`examples/fuel.txt` is benchmark problem `fuel_procurement-4`. Its reference optimum
is 1,589,850 MXN, so you can check the answer yourself.

## How it works

```mermaid
flowchart LR
    P[Problem in plain English] --> G[Claude: formulation + PuLP code]
    G --> S[Sandbox: run with CBC solver]
    S -->|error / infeasible / unbounded| R[Repair prompt with solver feedback]
    R --> G
    S -->|Optimal| V[Self-review: re-check every constraint]
    V -->|revised| S
    V -->|confirmed| A[Answer: objective, decisions, code]
```

| Mode | What it does |
|---|---|
| `single` | One generation, no feedback. The baseline. |
| `repair` | Runs the code; on an exception or a non-optimal status, sends the error back to Claude to fix (up to 3 generations). |
| `review` | `repair`, then one audit pass: Claude re-reads the problem against its own solution and may revise the model. A revision that breaks the model gets one repair; otherwise the earlier answer stands. |

**Design choices**

- **Structured outputs.** Claude returns `{"formulation", "code"}` against a JSON schema, so replies always parse.
- **Sandboxed execution.** Generated code runs in a separate process with a temporary directory, a hard timeout, and an environment stripped of API keys. This guards against accidents, not attacks: run inside Docker for untrusted input.
- **Code-controlled loop.** The workflow is plain Python (`optipilot/pilot.py`), not an open-ended agent, so every step is deterministic, logged and testable.
- **Refusal handling.** Requests use server-side fallbacks, and refusals and truncated responses are surfaced instead of being parsed as answers.

## Benchmark

`bench/generators.py` builds 40 problems across 10 families. Each has a hand-written
reference model that computes the true optimum, and the LLM never sees it.

| Family | What makes it tricky |
|---|---|
| knapsack | binary choices, mutually exclusive and dependent projects |
| transportation | unbalanced supply and demand |
| assignment | more workers than tasks: "exactly one" vs "at most one" |
| product_mix | integer units, contract minimums, market caps |
| diet | fractional servings, upper and lower nutrient bounds |
| facility_location | fixed costs linked to capacity (big-M) |
| shift_scheduling | cyclic coverage: the night shift wraps to the next day |
| lot_sizing | inventory balance across months, setup costs |
| bin_packing | pure combinatorial assignment |
| fuel_procurement | integer tanker loads, a mandated 50–60% supplier share, conditional minimums |

A problem is **solved** when the final model is Optimal and its objective matches the
reference optimum within a relative tolerance of 1e-4.

### Hard tier

The standard tier turned out too easy for the strongest model (see Results), so
`bench/hard_generators.py` adds 24 problems across 8 families, written as prose, each
with at least one deliberate trap:

| Family | Trap |
|---|---|
| hard_fuel_discount | prices in MXN per m³ vs per litre; an all-units volume discount; an irrelevant "last month 70%" fact |
| hard_blending | octane is a volume-weighted average, so the quality rule must be linearized |
| hard_truck_transport | cost is per truck trip, not per pallet (integer trucks); one closed route |
| hard_part_time_staffing | cyclic 8-hour shifts plus a "part-timers ≤ one third of staff on duty" ratio |
| hard_single_source_location | each store served by exactly one site; at most two sites open |
| hard_workforce_planning | hiring, layoffs, overtime and inventory linked across months; a distractor fact |
| hard_capital_budgeting | unspent year-1 budget carries into year 2, but not the reverse |
| hard_backorder_lot_sizing | capacity in machine hours, backorder penalties, and an end-of-horizon safety stock |

```bash
python bench/run_eval.py --set hard
```

A trap is not guaranteed to change the optimum in every instance, so read the
per-problem failures, not only the totals.

### Results

> Not run yet. Run the benchmark (below) and paste `bench/results/<run>/summary.md`
> here. Report the numbers as measured, including failures.

## Quick start

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...            # your key
python -m optipilot.cli "A bakery makes bread ($3 profit) and cake ($5 profit) ..."
```

Run the benchmark (start small: each run makes 1–4 API calls per problem):

```bash
python bench/run_eval.py --limit 10 --modes single repair review
python bench/run_eval.py                      # all 40 problems, all 3 modes
```

Options: `--model`, `--effort low|medium|high|xhigh|max`, `--families`, `--workers`.
Each run writes per-problem records (steps, tokens, cost, final code) to
`bench/results/<timestamp>/`.

Run the tests (no API key needed; Claude is replaced by a scripted stand-in):

```bash
python -m pytest -q
```

Docker:

```bash
docker build -t optipilot .
docker run --rm -e ANTHROPIC_API_KEY optipilot python bench/run_eval.py --limit 10
```

## Project layout

```text
optipilot/
  llm.py       Claude client, system prompt, JSON schema, token and cost tracking
  sandbox.py   isolated execution of generated code
  pilot.py     single / repair / review workflow
  cli.py       command line interface
bench/
  generators.py      10 problem families with reference models
  build_benchmark.py writes problems.jsonl
  run_eval.py        scores modes, writes results and a summary
tests/
  test_core.py       sandbox, benchmark and workflow tests
```

## Background

OptiPilot grew out of [VectorBulls](https://github.com/AnjaneyaBhardwaj/Vector_Bulls),
a fuel procurement engine where I formulated a MILP by hand to split orders across
suppliers under a regulatory supplier-share floor. OptiPilot asks the next question:
can an LLM write such models itself, and how do you measure when it gets them right?

## License

MIT
