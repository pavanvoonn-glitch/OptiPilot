"""
Hard benchmark tier.

Each family hides at least one trap that a careful modeller handles and a
hasty one misses:
  * unit conversions        (prices per m3 vs per litre, hours per unit)
  * irrelevant information  (facts that must NOT become constraints)
  * conditional logic       (all-units discounts, either/or, at-most-k)
  * non-obvious linearization (blend-quality ratios, staffing ratios)
  * linking across periods  (budget carry-over, backorders, workforce)

Problems are written as prose rather than bullet lists. As in the standard
tier, every problem has a hand-written reference model that is never shown to
the LLM.
"""

from __future__ import annotations

import math
import random

import pulp

from bench.generators import Problem, _names


def _status(prob: pulp.LpProblem) -> str:
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=120))
    return pulp.LpStatus[prob.status]


def _retrying(build, family: str, seed: int, sense: str) -> Problem:
    """Draw instances until the reference model is feasible (deterministic per seed)."""
    for attempt in range(50):
        r = random.Random(seed * 1009 + attempt)
        text, prob = build(r, seed)
        if _status(prob) == "Optimal":
            return Problem(f"hard_{family}-{seed}", f"hard_{family}", text, sense,
                           round(pulp.value(prob.objective), 6))
    raise RuntimeError(f"no feasible instance for {family} seed {seed}")


# ── H1. Fuel procurement: m3 units, all-units discount, a distractor ────────

def _fuel_discount(r: random.Random, seed: int):
    need_m3 = r.choice([80, 95, 110, 125])
    load = 5000
    state_m3 = r.randint(21300, 21800)            # MXN per m3
    gulf, norte = round(r.uniform(20.6, 21.0), 2), round(r.uniform(20.9, 21.3), 2)
    disc_loads, disc = r.randint(7, 9), round(r.uniform(0.3, 0.6), 2)
    gulf_max, norte_min, norte_max = r.randint(11, 14), 3, r.randint(8, 10)
    share = r.choice([0.5, 0.55])
    text = (
        f"Our station in Monterrey has 14 pumps and runs 24 hours a day. Last month "
        f"we bought 70% of our diesel from StateFuel. This month we need at least "
        f"{need_m3} cubic metres of diesel (1 cubic metre = 1,000 litres), delivered "
        f"in whole tanker loads of {load:,} litres. StateFuel quotes {state_m3:,} MXN "
        f"per cubic metre delivered. Gulf Energy charges {gulf:.2f} MXN per litre, but "
        f"if we take {disc_loads} or more loads from Gulf Energy this month, the price "
        f"of every Gulf Energy litre drops by {disc:.2f} MXN. Gulf Energy can deliver "
        f"at most {gulf_max} loads. Norte Petro charges {norte:.2f} MXN per litre; if "
        f"we use Norte Petro at all it requires at least {norte_min} loads, and it can "
        f"deliver at most {norte_max}. Regulation says at least {int(share * 100)}% of "
        f"the litres we buy this month must come from StateFuel. What is the lowest "
        f"possible total cost in MXN?"
    )
    p = pulp.LpProblem("fuel_discount", pulp.LpMinimize)
    s = pulp.LpVariable("s", lowBound=0, cat="Integer")
    g = pulp.LpVariable("g", lowBound=0, upBound=gulf_max, cat="Integer")
    n = pulp.LpVariable("n", lowBound=0, upBound=norte_max, cat="Integer")
    yn, z = pulp.LpVariable("yn", cat="Binary"), pulp.LpVariable("z", cat="Binary")
    w = pulp.LpVariable("w", lowBound=0)          # Gulf loads that receive the discount
    p += (state_m3 / 1000 * load * s + gulf * load * g - disc * load * w + norte * load * n)
    p += load * (s + g + n) >= need_m3 * 1000
    p += s >= share * (s + g + n)
    p += n >= norte_min * yn
    p += n <= norte_max * yn
    p += g >= disc_loads * z
    p += w <= g
    p += w <= gulf_max * z
    return text, p


# ── H2. Gasoline blending: quality is a weighted average ────────────────────

def _blending(r: random.Random, seed: int):
    comps = ["straight-run naphtha", "reformate", "alkylate", "FCC gasoline"]
    octane = [r.randint(80, 84), r.randint(96, 100), r.randint(93, 96), r.randint(88, 91)]
    cost = [r.randint(52, 60), r.randint(78, 88), r.randint(80, 92), r.randint(64, 72)]
    avail = [r.randint(300, 800) for _ in comps]
    price_r, price_p = r.randint(85, 95), r.randint(100, 112)
    oct_r, oct_p = 87, 91
    max_r, min_p, max_p = r.randint(700, 1100), r.randint(150, 300), r.randint(500, 800)
    text = (
        "A small refinery blends four components into two gasolines. Octane blends "
        "linearly by volume: a blend's octane is the volume-weighted average of its "
        "components' octane numbers. "
        + " ".join(f"{comps[i].capitalize()} has octane {octane[i]}, costs ${cost[i]} per "
                   f"barrel, and {avail[i]} barrels are available." for i in range(4))
        + f" Regular gasoline needs octane of at least {oct_r} and sells for ${price_r} "
          f"per barrel; at most {max_r} barrels of regular can be sold. Premium needs "
          f"octane of at least {oct_p} and sells for ${price_p} per barrel; a contract "
          f"requires at least {min_p} barrels of premium and the market takes at most "
          f"{max_p}. Components that are not used are simply kept. Volumes can be "
          "fractional. Maximize profit (sales revenue minus the cost of components used)."
    )
    p = pulp.LpProblem("blend", pulp.LpMaximize)
    x = {(c, k): pulp.LpVariable(f"x{c}_{k}", lowBound=0) for c in range(4) for k in "RP"}
    vol = {k: pulp.lpSum(x[c, k] for c in range(4)) for k in "RP"}
    p += price_r * vol["R"] + price_p * vol["P"] - pulp.lpSum(
        cost[c] * (x[c, "R"] + x[c, "P"]) for c in range(4))
    for c in range(4):
        p += x[c, "R"] + x[c, "P"] <= avail[c]
    p += pulp.lpSum(octane[c] * x[c, "R"] for c in range(4)) >= oct_r * vol["R"]
    p += pulp.lpSum(octane[c] * x[c, "P"] for c in range(4)) >= oct_p * vol["P"]
    p += vol["R"] <= max_r
    p += vol["P"] >= min_p
    p += vol["P"] <= max_p
    return text, p


# ── H3. Transport priced per truck, with a closed route ─────────────────────

def _truck_transport(r: random.Random, seed: int):
    plants, dcs = _names("Plant", 3), _names("Hub", 4)
    demand = [r.randint(30, 90) for _ in dcs]
    supply = [int(math.ceil(sum(demand) * f)) for f in (0.5, 0.45, 0.4)]
    trip = [[r.randint(250, 900) for _ in dcs] for _ in plants]
    cap = 18
    text = (
        "We move pallets from three plants to four distribution hubs. Each pallet "
        f"weighs about 600 kg. A truck carries at most {cap} pallets, and we pay a flat "
        "price per truck trip on each route no matter how full the truck is. "
        + " ".join(f"{plants[i]} has {supply[i]} pallets available." for i in range(3))
        + " " + " ".join(f"{dcs[j]} must receive at least {demand[j]} pallets." for j in range(4))
        + " Price per truck trip: "
        + "; ".join(f"from {plants[i]} to " + ", ".join(f"{dcs[j]} ${trip[i][j]}" for j in range(4))
                    for i in range(3))
        + f". The bridge between {plants[2]} and {dcs[3]} is closed, so nothing can be "
          f"shipped on that route. Pallets are shipped whole. What is the minimum total "
          "trucking cost?"
    )
    p = pulp.LpProblem("trucks", pulp.LpMinimize)
    x = [[pulp.LpVariable(f"x{i}{j}", lowBound=0, cat="Integer") for j in range(4)] for i in range(3)]
    t = [[pulp.LpVariable(f"t{i}{j}", lowBound=0, cat="Integer") for j in range(4)] for i in range(3)]
    p += pulp.lpSum(trip[i][j] * t[i][j] for i in range(3) for j in range(4))
    for i in range(3):
        p += pulp.lpSum(x[i]) <= supply[i]
        for j in range(4):
            p += x[i][j] <= cap * t[i][j]
    for j in range(4):
        p += pulp.lpSum(x[i][j] for i in range(3)) >= demand[j]
    p += x[2][3] == 0
    return text, p


# ── H4. Staffing with full-timers, part-timers and a ratio cap ──────────────

def _part_time_staffing(r: random.Random, seed: int):
    periods = ["00:00-04:00", "04:00-08:00", "08:00-12:00",
               "12:00-16:00", "16:00-20:00", "20:00-24:00"]
    need = [r.randint(4, 15) for _ in periods]
    full, part = r.randint(200, 240), r.randint(110, 140)
    text = (
        "A call centre runs 24 hours in six 4-hour periods (00:00-04:00, 04:00-08:00, "
        "08:00-12:00, 12:00-16:00, 16:00-20:00, 20:00-24:00). Minimum agents on duty: "
        + ", ".join(f"{periods[t]} needs {need[t]}" for t in range(6))
        + f". A full-time agent works two consecutive periods (8 hours) and costs "
          f"${full} per shift; full-time shifts may start at the beginning of any period, "
          f"and one starting at 20:00 covers 00:00-04:00 of the next day, since the "
          f"schedule repeats daily. A part-time agent works a single period and costs "
          f"${part}. In every period, part-time agents may make up at most one third of "
          "the agents on duty. Minimize the daily staffing cost."
    )
    p = pulp.LpProblem("staff", pulp.LpMinimize)
    f = [pulp.LpVariable(f"f{t}", lowBound=0, cat="Integer") for t in range(6)]
    q = [pulp.LpVariable(f"q{t}", lowBound=0, cat="Integer") for t in range(6)]
    p += pulp.lpSum(full * f[t] + part * q[t] for t in range(6))
    for t in range(6):
        on_full = f[t] + f[(t - 1) % 6]
        p += on_full + q[t] >= need[t]
        p += 3 * q[t] <= on_full + q[t]
    return text, p


# ── H5. Facility location: single sourcing, at most two sites ───────────────

def _single_source_location(r: random.Random, seed: int):
    fac, cus = _names("Site", 4), _names("Store", 6)
    demand = [r.randint(10, 35) for _ in cus]
    cap = [int(math.ceil(sum(demand) * r.uniform(0.45, 0.75))) for _ in fac]
    fixed = [r.randint(400, 1200) for _ in fac]
    ship = [[r.randint(1, 9) for _ in cus] for _ in fac]
    text = (
        "A chain wants to open distribution sites. "
        + " ".join(f"{fac[i]} would cost ${fixed[i]} per week to run and can supply up to "
                   f"{cap[i]} units per week." for i in range(4))
        + " Weekly demand: " + ", ".join(f"{cus[j]} {demand[j]} units" for j in range(6))
        + ". For simplicity of operations, each store must receive all of its goods from "
          "exactly one site, and the chain will open at most two sites. Shipping cost per "
          "unit: "
        + "; ".join(f"from {fac[i]} to " + ", ".join(f"{cus[j]} ${ship[i][j]}" for j in range(6))
                    for i in range(4))
        + ". Minimize total weekly cost: running costs of open sites plus shipping."
    )
    p = pulp.LpProblem("single_source", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y{i}", cat="Binary") for i in range(4)]
    a = [[pulp.LpVariable(f"a{i}{j}", cat="Binary") for j in range(6)] for i in range(4)]
    p += pulp.lpSum(fixed[i] * y[i] for i in range(4)) + pulp.lpSum(
        ship[i][j] * demand[j] * a[i][j] for i in range(4) for j in range(6))
    for j in range(6):
        p += pulp.lpSum(a[i][j] for i in range(4)) == 1
    for i in range(4):
        p += pulp.lpSum(demand[j] * a[i][j] for j in range(6)) <= cap[i] * y[i]
    p += pulp.lpSum(y) <= 2
    return text, p


# ── H6. Aggregate planning with hiring, layoffs and overtime ────────────────

def _workforce_planning(r: random.Random, seed: int):
    months = ["July", "August", "September", "October"]
    demand = [r.randint(160, 340) for _ in months]
    w0, per, ot_max = r.randint(8, 12), 20, 6
    wage, hire, fire = r.randint(2800, 3400), r.randint(900, 1500), r.randint(1200, 2000)
    ot_cost, hold = r.randint(45, 70), r.randint(4, 9)
    text = (
        f"A furniture maker starts July with {w0} workers and no finished stock. Monthly "
        "demand is " + ", ".join(f"{months[t]} {demand[t]} chairs" for t in range(4))
        + f", and it must be met on time. Each worker on the payroll in a month costs "
          f"${wage} and builds {per} chairs in regular time; each worker can also build up "
          f"to {ot_max} extra chairs in overtime at ${ot_cost} per chair. Workers can be "
          f"hired at the start of any month for ${hire} each or laid off for ${fire} each. "
          f"Chairs left in stock at the end of a month cost ${hold} each to store. The "
          "company's founder started the business in 1998. Workers and chairs are whole "
          "numbers. Minimize the total cost over the four months."
    )
    p = pulp.LpProblem("workforce", pulp.LpMinimize)
    W = [pulp.LpVariable(f"W{t}", lowBound=0, cat="Integer") for t in range(4)]
    H = [pulp.LpVariable(f"H{t}", lowBound=0, cat="Integer") for t in range(4)]
    F = [pulp.LpVariable(f"F{t}", lowBound=0, cat="Integer") for t in range(4)]
    R = [pulp.LpVariable(f"R{t}", lowBound=0, cat="Integer") for t in range(4)]
    O = [pulp.LpVariable(f"O{t}", lowBound=0, cat="Integer") for t in range(4)]
    I = [pulp.LpVariable(f"I{t}", lowBound=0, cat="Integer") for t in range(4)]
    p += pulp.lpSum(wage * W[t] + hire * H[t] + fire * F[t] + ot_cost * O[t] + hold * I[t]
                    for t in range(4))
    for t in range(4):
        p += W[t] == (W[t - 1] if t else w0) + H[t] - F[t]
        p += R[t] <= per * W[t]
        p += O[t] <= ot_max * W[t]
        p += (I[t - 1] if t else 0) + R[t] + O[t] - demand[t] == I[t]
    return text, p


# ── H7. Two-year capital budgeting with carry-over and dependencies ─────────

def _capital_budgeting(r: random.Random, seed: int):
    n = 8
    names = _names("Project", n)
    c1 = [r.randint(5, 30) for _ in range(n)]
    c2 = [r.randint(5, 30) for _ in range(n)]
    npv = [r.randint(15, 70) for _ in range(n)]
    b1, b2 = int(0.4 * sum(c1)), int(0.35 * sum(c2))
    text = (
        f"The board is selecting capital projects for the next two years. A project is "
        f"either fully done or not at all, and a chosen project spends money in both "
        f"years. The budget is ${b1}M in year 1 and ${b2}M in year 2. Money not spent "
        f"in year 1 can be carried over and spent in year 2, but year-2 money cannot be "
        f"spent in year 1. "
        + " ".join(f"{names[i]} costs ${c1[i]}M in year 1 and ${c2[i]}M in year 2 and has "
                   f"a net present value of ${npv[i]}M." for i in range(n))
        + f" {names[0]} and {names[1]} use the same site, so at most one of them can be "
          f"chosen. {names[4]} only makes sense if {names[5]} is also chosen. At least "
          f"three projects must be chosen. Maximize total net present value."
    )
    p = pulp.LpProblem("capital", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(n)]
    spend1 = pulp.lpSum(c1[i] * x[i] for i in range(n))
    p += pulp.lpSum(npv[i] * x[i] for i in range(n))
    p += spend1 <= b1
    p += pulp.lpSum(c2[i] * x[i] for i in range(n)) <= b2 + (b1 - spend1)
    p += x[0] + x[1] <= 1
    p += x[4] <= x[5]
    p += pulp.lpSum(x) >= 3
    return text, p


# ── H8. Lot sizing with hours, backorders and safety stock ──────────────────

def _backorder_lot_sizing(r: random.Random, seed: int):
    months = ["January", "February", "March", "April", "May"]
    demand = [r.randint(60, 160) for _ in months]
    hours_per_unit = 1.5
    hours = int(math.ceil(max(demand) * hours_per_unit * r.uniform(0.85, 1.05)))
    unit, hold, back = r.randint(8, 14), r.randint(2, 4), r.randint(9, 15)
    setup, safety = r.randint(200, 450), r.randint(15, 30)
    text = (
        f"A plant schedules production of one product over five months starting with no "
        f"inventory and no backlog. Demand: "
        + ", ".join(f"{months[t]} {demand[t]} units" for t in range(5))
        + f". Each unit takes {hours_per_unit} machine hours, and {hours} machine hours are "
          f"available each month. Making a unit costs ${unit}, and any month with production "
          f"incurs a ${setup} setup cost. Demand that cannot be met in its month may be "
          f"backordered and delivered later, at a penalty of ${back} per unit for each month "
          f"it is late; inventory held at the end of a month costs ${hold} per unit. All "
          f"backorders must be cleared by the end of May, and at least {safety} units must "
          f"be in stock at the end of May. Units may be fractional. Minimize total cost."
    )
    p = pulp.LpProblem("backorders", pulp.LpMinimize)
    q = [pulp.LpVariable(f"q{t}", lowBound=0) for t in range(5)]
    I = [pulp.LpVariable(f"I{t}", lowBound=0) for t in range(5)]
    B = [pulp.LpVariable(f"B{t}", lowBound=0) for t in range(5)]
    y = [pulp.LpVariable(f"y{t}", cat="Binary") for t in range(5)]
    p += pulp.lpSum(unit * q[t] + setup * y[t] + hold * I[t] + back * B[t] for t in range(5))
    for t in range(5):
        prev = (I[t - 1] - B[t - 1]) if t else 0
        p += prev + q[t] - demand[t] == I[t] - B[t]
        p += hours_per_unit * q[t] <= hours * y[t]
    p += B[4] == 0
    p += I[4] >= safety
    return text, p


HARD_FAMILIES = {
    "fuel_discount": (_fuel_discount, "min"),
    "blending": (_blending, "max"),
    "truck_transport": (_truck_transport, "min"),
    "part_time_staffing": (_part_time_staffing, "min"),
    "single_source_location": (_single_source_location, "min"),
    "workforce_planning": (_workforce_planning, "min"),
    "capital_budgeting": (_capital_budgeting, "max"),
    "backorder_lot_sizing": (_backorder_lot_sizing, "min"),
}


def build_hard(seeds=(1, 2, 3)) -> list[Problem]:
    return [_retrying(fn, fam, seed, sense)
            for fam, (fn, sense) in HARD_FAMILIES.items() for seed in seeds]
