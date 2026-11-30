"""
Benchmark problem generators.

Each family turns a random seed into:
  * a plain-English problem statement (what OptiPilot receives), and
  * a reference PuLP model that computes the true optimal objective.

The reference models are written by hand and never shown to the LLM. They are
the ground truth the evaluation scores against.
"""

from __future__ import annotations

import math
import random
import string
from dataclasses import dataclass

import pulp


@dataclass
class Problem:
    id: str
    family: str
    text: str
    sense: str              # "min" or "max"
    optimal_objective: float


def _solve(prob: pulp.LpProblem) -> float:
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        raise RuntimeError(f"reference model for {prob.name} is {status}")
    return round(pulp.value(prob.objective), 6)


def _names(prefix: str, n: int) -> list[str]:
    return [f"{prefix} {string.ascii_uppercase[i]}" for i in range(n)]


# ── 1. Project selection (knapsack with logical constraints) ────────────────

def knapsack(seed: int) -> Problem:
    r = random.Random(seed)
    n = r.randint(6, 9)
    names = _names("Project", n)
    cost = [r.randint(10, 60) for _ in range(n)]
    value = [r.randint(20, 120) for _ in range(n)]
    budget = int(0.45 * sum(cost))
    exclusive = seed % 2 == 1
    lines = [f"- {names[i]}: costs ${cost[i]}k and is worth {value[i]} points"
             for i in range(n)]
    text = (
        f"A company is choosing which R&D projects to fund this year. The total "
        f"budget is ${budget}k. Each project is either fully funded or not funded "
        f"at all.\n" + "\n".join(lines) + "\n"
    )
    if exclusive:
        text += (f"{names[0]} and {names[1]} are mutually exclusive: at most one of "
                 f"them can be funded. {names[2]} can only be funded if {names[3]} "
                 f"is also funded.\n")
    text += "Which projects should be funded to maximize the total points?"

    p = pulp.LpProblem("knapsack", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(n)]
    p += pulp.lpSum(value[i] * x[i] for i in range(n))
    p += pulp.lpSum(cost[i] * x[i] for i in range(n)) <= budget
    if exclusive:
        p += x[0] + x[1] <= 1
        p += x[2] <= x[3]
    return Problem(f"knapsack-{seed}", "knapsack", text, "max", _solve(p))


# ── 2. Transportation ────────────────────────────────────────────────────────

def transportation(seed: int) -> Problem:
    r = random.Random(seed)
    m, n = 3, r.randint(3, 5)
    plants, cities = _names("Plant", m), _names("City", n)
    demand = [r.randint(20, 60) for _ in range(n)]
    total = sum(demand)
    supply = [int(math.ceil(total * share)) for share in (0.45, 0.4, 0.35)]
    cost = [[r.randint(2, 15) for _ in range(n)] for _ in range(m)]
    text = (
        "A manufacturer ships pallets from its plants to cities.\n"
        + "\n".join(f"- {plants[i]} can ship at most {supply[i]} pallets." for i in range(m))
        + "\n"
        + "\n".join(f"- {cities[j]} needs at least {demand[j]} pallets." for j in range(n))
        + "\nShipping cost in dollars per pallet:\n"
        + "\n".join(
            f"- From {plants[i]}: " + ", ".join(f"{cities[j]} ${cost[i][j]}" for j in range(n))
            for i in range(m))
        + "\nPallets can be split across routes in any amount. "
          "Find the minimum total shipping cost."
    )
    p = pulp.LpProblem("transport", pulp.LpMinimize)
    x = [[pulp.LpVariable(f"x{i}_{j}", lowBound=0) for j in range(n)] for i in range(m)]
    p += pulp.lpSum(cost[i][j] * x[i][j] for i in range(m) for j in range(n))
    for i in range(m):
        p += pulp.lpSum(x[i]) <= supply[i]
    for j in range(n):
        p += pulp.lpSum(x[i][j] for i in range(m)) >= demand[j]
    return Problem(f"transportation-{seed}", "transportation", text, "min", _solve(p))


# ── 3. Assignment (more workers than tasks) ─────────────────────────────────

def assignment(seed: int) -> Problem:
    r = random.Random(seed)
    tasks = r.randint(4, 5)
    workers = tasks + (seed % 2)
    wn, tn = _names("Worker", workers), _names("Task", tasks)
    hours = [[r.randint(3, 20) for _ in range(tasks)] for _ in range(workers)]
    text = (
        f"A manager must assign {workers} workers to {tasks} tasks. Every task must "
        f"be done by exactly one worker, and each worker can do at most one task.\n"
        "Hours each worker needs for each task:\n"
        + "\n".join(f"- {wn[w]}: " + ", ".join(f"{tn[t]} {hours[w][t]}h" for t in range(tasks))
                    for w in range(workers))
        + "\nMinimize the total hours worked."
    )
    p = pulp.LpProblem("assign", pulp.LpMinimize)
    x = [[pulp.LpVariable(f"x{w}_{t}", cat="Binary") for t in range(tasks)] for w in range(workers)]
    p += pulp.lpSum(hours[w][t] * x[w][t] for w in range(workers) for t in range(tasks))
    for t in range(tasks):
        p += pulp.lpSum(x[w][t] for w in range(workers)) == 1
    for w in range(workers):
        p += pulp.lpSum(x[w]) <= 1
    return Problem(f"assignment-{seed}", "assignment", text, "min", _solve(p))


# ── 4. Product mix with contracts and market limits ─────────────────────────

def product_mix(seed: int) -> Problem:
    r = random.Random(seed)
    k = r.randint(3, 4)
    prods = _names("Product", k)
    res = ["cutting", "assembly", "finishing"]
    profit = [r.randint(20, 70) for _ in range(k)]
    use = [[r.randint(1, 6) for _ in range(k)] for _ in res]
    cap = [r.randint(150, 300) for _ in res]
    min_units, max_units = r.randint(5, 10), r.randint(15, 30)
    text = (
        "A workshop decides how many units of each product to make this week. "
        "Units must be whole numbers.\n"
        + "\n".join(f"- {prods[i]} earns ${profit[i]} profit per unit." for i in range(k))
        + "\nHours needed per unit and hours available this week:\n"
        + "\n".join(f"- {res[j].capitalize()} ({cap[j]} hours available): "
                    + ", ".join(f"{prods[i]} {use[j][i]}h" for i in range(k))
                    for j in range(len(res)))
        + f"\nA contract requires at least {min_units} units of {prods[1]}. "
          f"The market will buy at most {max_units} units of {prods[0]}.\n"
          "Maximize total profit."
    )
    p = pulp.LpProblem("mix", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", lowBound=0, cat="Integer") for i in range(k)]
    p += pulp.lpSum(profit[i] * x[i] for i in range(k))
    for j in range(len(res)):
        p += pulp.lpSum(use[j][i] * x[i] for i in range(k)) <= cap[j]
    p += x[1] >= min_units
    p += x[0] <= max_units
    return Problem(f"product_mix-{seed}", "product_mix", text, "max", _solve(p))


# ── 5. Diet / blending ──────────────────────────────────────────────────────

def diet(seed: int) -> Problem:
    r = random.Random(seed)
    foods = ["oats", "rice", "lentils", "milk", "eggs", "peanut butter"][: r.randint(5, 6)]
    n = len(foods)
    cost = [round(r.uniform(0.2, 1.5), 2) for _ in range(n)]
    cal = [r.randint(80, 300) for _ in range(n)]
    pro = [r.randint(2, 18) for _ in range(n)]
    fat = [r.randint(1, 16) for _ in range(n)]
    ref = [r.uniform(0.5, 3.0) for _ in range(n)]          # guarantees feasibility
    cal_min = int(0.9 * sum(c * w for c, w in zip(cal, ref)))
    pro_min = int(0.9 * sum(c * w for c, w in zip(pro, ref)))
    fat_max = int(math.ceil(1.2 * sum(c * w for c, w in zip(fat, ref))))
    text = (
        "Plan the cheapest daily menu. Servings can be fractional, and no food can "
        "exceed 4 servings per day.\nPer serving:\n"
        + "\n".join(f"- {foods[i]}: ${cost[i]:.2f}, {cal[i]} calories, {pro[i]} g protein, "
                    f"{fat[i]} g fat" for i in range(n))
        + f"\nThe menu needs at least {cal_min} calories and at least {pro_min} g of "
          f"protein, and at most {fat_max} g of fat. What is the minimum daily cost?"
    )
    p = pulp.LpProblem("diet", pulp.LpMinimize)
    x = [pulp.LpVariable(f"x{i}", lowBound=0, upBound=4) for i in range(n)]
    p += pulp.lpSum(cost[i] * x[i] for i in range(n))
    p += pulp.lpSum(cal[i] * x[i] for i in range(n)) >= cal_min
    p += pulp.lpSum(pro[i] * x[i] for i in range(n)) >= pro_min
    p += pulp.lpSum(fat[i] * x[i] for i in range(n)) <= fat_max
    return Problem(f"diet-{seed}", "diet", text, "min", _solve(p))


# ── 6. Capacitated facility location ────────────────────────────────────────

def facility_location(seed: int) -> Problem:
    r = random.Random(seed)
    nf, nc = 4, r.randint(4, 6)
    fac, cus = _names("Warehouse", nf), _names("Store", nc)
    demand = [r.randint(10, 40) for _ in range(nc)]
    cap = [int(math.ceil(sum(demand) * r.uniform(0.35, 0.6))) for _ in range(nf)]
    fixed = [r.randint(300, 900) for _ in range(nf)]
    ship = [[r.randint(2, 12) for _ in range(nc)] for _ in range(nf)]
    text = (
        "A retailer must decide which warehouses to open. An open warehouse has a "
        "fixed weekly cost and a capacity; a closed one ships nothing.\n"
        + "\n".join(f"- {fac[i]}: fixed cost ${fixed[i]}, capacity {cap[i]} units" for i in range(nf))
        + "\nWeekly store demand (must be fully met; a store may be served by several warehouses):\n"
        + "\n".join(f"- {cus[j]}: {demand[j]} units" for j in range(nc))
        + "\nShipping cost per unit:\n"
        + "\n".join(f"- From {fac[i]}: " + ", ".join(f"{cus[j]} ${ship[i][j]}" for j in range(nc))
                    for i in range(nf))
        + "\nMinimize total weekly cost (fixed costs plus shipping)."
    )
    p = pulp.LpProblem("facility", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y{i}", cat="Binary") for i in range(nf)]
    x = [[pulp.LpVariable(f"x{i}_{j}", lowBound=0) for j in range(nc)] for i in range(nf)]
    p += pulp.lpSum(fixed[i] * y[i] for i in range(nf)) + pulp.lpSum(
        ship[i][j] * x[i][j] for i in range(nf) for j in range(nc))
    for j in range(nc):
        p += pulp.lpSum(x[i][j] for i in range(nf)) >= demand[j]
    for i in range(nf):
        p += pulp.lpSum(x[i]) <= cap[i] * y[i]
    return Problem(f"facility_location-{seed}", "facility_location", text, "min", _solve(p))


# ── 7. Cyclic shift scheduling ──────────────────────────────────────────────

def shift_scheduling(seed: int) -> Problem:
    r = random.Random(seed)
    periods = ["00:00-04:00", "04:00-08:00", "08:00-12:00",
               "12:00-16:00", "16:00-20:00", "20:00-24:00"]
    need = [r.randint(3, 14) for _ in periods]
    premium = seed % 2 == 0
    wage = [180, 160, 150, 150, 150, 170] if premium else [1] * 6
    text = (
        "A hospital ward runs around the clock in six 4-hour periods. Each nurse "
        "works one 8-hour shift: two consecutive periods. Shifts can start at the "
        "beginning of any period, and a shift starting at 20:00 continues into "
        "00:00-04:00 of the next day (the schedule repeats every day).\n"
        "Minimum nurses on duty in each period:\n"
        + "\n".join(f"- {periods[t]}: {need[t]}" for t in range(6))
    )
    if premium:
        text += ("\nThe cost of one nurse's shift depends on its start time: "
                 + ", ".join(f"starting {periods[t][:5]} costs ${wage[t]}" for t in range(6))
                 + ".\nMinimize the total daily wage cost.")
    else:
        text += "\nMinimize the total number of nurses needed per day."
    p = pulp.LpProblem("shifts", pulp.LpMinimize)
    x = [pulp.LpVariable(f"x{t}", lowBound=0, cat="Integer") for t in range(6)]
    p += pulp.lpSum(wage[t] * x[t] for t in range(6))
    for t in range(6):
        p += x[t] + x[(t - 1) % 6] >= need[t]
    return Problem(f"shift_scheduling-{seed}", "shift_scheduling", text, "min", _solve(p))


# ── 8. Multi-period lot sizing with setup costs ─────────────────────────────

def lot_sizing(seed: int) -> Problem:
    r = random.Random(seed)
    months = ["January", "February", "March", "April", "May"][: r.randint(4, 5)]
    T = len(months)
    demand = [r.randint(40, 120) for _ in range(T)]
    cap = int(math.ceil(1.3 * max(demand)))
    unit, hold, setup = r.randint(5, 12), r.randint(1, 4), r.randint(150, 400)
    text = (
        "A factory plans production for the next months. There is no starting "
        "inventory, and demand must be met on time every month (no backorders).\n"
        + "\n".join(f"- {months[t]} demand: {demand[t]} units" for t in range(T))
        + f"\nThe factory can produce at most {cap} units in a month. Each unit costs "
          f"${unit} to make. Any month in which production happens incurs a ${setup} "
          f"setup cost. Units left in stock at the end of a month cost ${hold} each to "
          "hold. Minimize total cost over the horizon."
    )
    p = pulp.LpProblem("lots", pulp.LpMinimize)
    q = [pulp.LpVariable(f"q{t}", lowBound=0) for t in range(T)]
    s = [pulp.LpVariable(f"s{t}", lowBound=0) for t in range(T)]
    y = [pulp.LpVariable(f"y{t}", cat="Binary") for t in range(T)]
    p += pulp.lpSum(unit * q[t] + hold * s[t] + setup * y[t] for t in range(T))
    for t in range(T):
        prev = s[t - 1] if t > 0 else 0
        p += prev + q[t] - demand[t] == s[t]
        p += q[t] <= cap * y[t]
    return Problem(f"lot_sizing-{seed}", "lot_sizing", text, "min", _solve(p))


# ── 9. Bin packing ──────────────────────────────────────────────────────────

def bin_packing(seed: int) -> Problem:
    r = random.Random(seed)
    n = r.randint(7, 9)
    size = [r.randint(2, 7) for _ in range(n)]
    capacity = 10
    items = _names("Box", n)
    text = (
        f"Boxes must be loaded into identical trucks that each carry at most "
        f"{capacity} tonnes. A box cannot be split between trucks.\n"
        + "\n".join(f"- {items[i]}: {size[i]} tonnes" for i in range(n))
        + "\nWhat is the minimum number of trucks needed?"
    )
    B = n
    p = pulp.LpProblem("binpack", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y{b}", cat="Binary") for b in range(B)]
    x = [[pulp.LpVariable(f"x{i}_{b}", cat="Binary") for b in range(B)] for i in range(n)]
    p += pulp.lpSum(y)
    for i in range(n):
        p += pulp.lpSum(x[i]) == 1
    for b in range(B):
        p += pulp.lpSum(size[i] * x[i][b] for i in range(n)) <= capacity * y[b]
    return Problem(f"bin_packing-{seed}", "bin_packing", text, "min", _solve(p))


# ── 10. Fuel procurement with a mandated supplier share ─────────────────────

def fuel_procurement(seed: int) -> Problem:
    r = random.Random(seed)
    sup = ["StateFuel", "Gulf Energy", "Norte Petro"]
    price = sorted(round(r.uniform(20.5, 23.0), 2) for _ in sup)
    price = [price[2], price[0], price[1]]   # mandated supplier is the most expensive
    tanker = 5000
    need = r.choice([60000, 75000, 90000, 105000])
    min_loads = [0, r.randint(2, 4), r.randint(2, 4)]
    max_loads = [40, r.randint(6, 10), r.randint(6, 10)]
    share = r.choice([0.5, 0.5, 0.6])
    text = (
        f"A fuel station must buy at least {need:,} litres of diesel this month. Fuel "
        f"arrives in whole tanker loads of {tanker:,} litres each. Delivered prices per litre:\n"
        + "\n".join(f"- {sup[i]}: {price[i]:.2f} MXN" for i in range(3))
        + f"\nRegulation requires that at least {int(share * 100)}% of all litres bought "
          f"this month come from {sup[0]}. If {sup[1]} is used at all, it must deliver at "
          f"least {min_loads[1]} loads; if {sup[2]} is used at all, at least {min_loads[2]} "
          f"loads. {sup[1]} can deliver at most {max_loads[1]} loads and {sup[2]} at most "
          f"{max_loads[2]} loads this month. Minimize the total cost in MXN."
    )
    p = pulp.LpProblem("fuel", pulp.LpMinimize)
    n = [pulp.LpVariable(f"n{i}", lowBound=0, upBound=max_loads[i], cat="Integer") for i in range(3)]
    y = [pulp.LpVariable(f"y{i}", cat="Binary") for i in range(3)]
    litres = [tanker * n[i] for i in range(3)]
    p += pulp.lpSum(price[i] * litres[i] for i in range(3))
    p += pulp.lpSum(litres) >= need
    p += litres[0] >= share * pulp.lpSum(litres)
    for i in (1, 2):
        p += n[i] >= min_loads[i] * y[i]
        p += n[i] <= max_loads[i] * y[i]
    return Problem(f"fuel_procurement-{seed}", "fuel_procurement", text, "min", _solve(p))


FAMILIES = [knapsack, transportation, assignment, product_mix, diet,
            facility_location, shift_scheduling, lot_sizing, bin_packing,
            fuel_procurement]


def build(seeds=(1, 2, 3, 4)) -> list[Problem]:
    return [family(seed) for family in FAMILIES for seed in seeds]
