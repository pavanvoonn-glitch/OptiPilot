"""
Analyze every benchmark run with SQL.

    python bench/analyze.py

Loads all bench/results/*/runs.jsonl into a DuckDB database
(bench/analysis/results.duckdb), runs the queries below, and writes
bench/analysis/report.md plus charts. Open the database yourself to ask new
questions:

    duckdb bench/analysis/results.duckdb
    SELECT model, mode, avg(correct::INT) FROM runs GROUP BY ALL;
"""

from __future__ import annotations

import glob
import json
import os
import re

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "bench", "results")
OUT = os.path.join(ROOT, "bench", "analysis")

# ── The questions, as SQL ────────────────────────────────────────────────────
# `runs` holds one row per (problem, mode, model) attempt. When the same
# combination was run more than once, only the most recent run is kept.

LEADERBOARD = """
SELECT problem_set, model, effort, mode,
       count(*)                                   AS problems,
       sum(correct::INT)                          AS solved,
       round(avg(correct::INT) * 100, 1)          AS accuracy_pct,
       round(avg(api_calls), 2)                   AS avg_api_calls,
       round(sum(cost_usd), 2)                    AS total_cost_usd,
       round(sum(cost_usd) / nullif(sum(correct::INT), 0), 4) AS cost_per_solved_usd
FROM runs
GROUP BY ALL
ORDER BY problem_set, model, effort, mode
"""

# Did repair/review turn a wrong first answer into a right final one,
# or a right first answer into a wrong one?
RESCUES = """
SELECT problem_set, model, mode,
       sum((NOT first_try_correct AND correct)::INT) AS rescued,
       sum((first_try_correct AND NOT correct)::INT) AS broken,
       sum((NOT first_try_correct)::INT)             AS wrong_first_try
FROM runs
WHERE mode <> 'single'
GROUP BY ALL
ORDER BY problem_set, model, mode
"""

FAMILY_DIFFICULTY = """
SELECT problem_set, family,
       count(*)                          AS attempts,
       round(avg(correct::INT) * 100, 1) AS accuracy_pct
FROM runs
GROUP BY ALL
ORDER BY accuracy_pct, family
"""

FAILURES = """
SELECT problem_set, model, mode, id,
       coalesce(error, 'objective ' || coalesce(objective::VARCHAR, 'none')
                || ' vs optimum ' || truth::VARCHAR) AS reason,
       steps
FROM runs
WHERE NOT correct
ORDER BY problem_set, id, model, mode
"""


def _legacy_meta(run_dir: str) -> dict:
    """Older runs did not store model/effort/set per row; read them from summary.md."""
    meta = {}
    try:
        with open(os.path.join(run_dir, "summary.md")) as f:
            head = f.read(400)
        m = re.search(r"[Mm]odel `([^`]+)`, effort `([^`]+)`", head)
        if m:
            meta["model"], meta["effort"] = m.group(1), m.group(2)
        s = re.search(r"Set `([^`]+)`", head)
        if s:
            meta["set"] = s.group(1)
    except OSError:
        pass
    return meta


def load_rows(results_dir: str | None = None) -> list[dict]:
    results_dir = results_dir or RESULTS
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "runs.jsonl"))):
        run_dir = os.path.dirname(path)
        meta = _legacy_meta(run_dir)
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                r.setdefault("model", meta.get("model", "unknown"))
                r.setdefault("effort", meta.get("effort", "unknown"))
                r.setdefault("set", meta.get("set", "hard" if r["id"].startswith("hard_") else "standard"))
                r["run"] = os.path.basename(run_dir)
                rows.append(r)
    return rows


def build_db(rows: list[dict], db_path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(db_path)
    con.execute("DROP TABLE IF EXISTS raw")
    con.execute("""
        CREATE TABLE raw (run VARCHAR, problem_set VARCHAR, model VARCHAR, effort VARCHAR,
                          mode VARCHAR, id VARCHAR, family VARCHAR, truth DOUBLE,
                          objective DOUBLE, correct BOOLEAN, first_try_correct BOOLEAN,
                          api_calls INTEGER, steps VARCHAR, error VARCHAR,
                          input_tokens BIGINT, output_tokens BIGINT, cost_usd DOUBLE,
                          seconds DOUBLE)""")
    con.executemany(
        "INSERT INTO raw VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r["run"], r["set"], r["model"], r["effort"], r["mode"], r["id"], r["family"],
          r["truth"], r["objective"], r["correct"], r["first_try_correct"], len(r["steps"]),
          ",".join(r["steps"]), r["error"], r["input_tokens"], r["output_tokens"],
          r["cost_usd"] or 0.0, r["seconds"]) for r in rows])
    # Keep only the latest attempt per (set, model, effort, mode, problem).
    con.execute("""
        CREATE OR REPLACE VIEW runs AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (
                PARTITION BY problem_set, model, effort, mode, id ORDER BY run DESC) AS rn
            FROM raw)
        WHERE rn = 1""")
    return con


def _md_table(con, sql: str) -> str:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    if not rows:
        return "_No rows._\n"
    fmt = lambda v: "" if v is None else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def charts(con, out_dir: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    data = con.execute("""
        SELECT problem_set, model || ' / ' || mode AS label,
               avg(correct::INT) * 100 AS acc, avg(cost_usd) AS cost
        FROM runs GROUP BY ALL ORDER BY problem_set, label""").fetchall()
    for problem_set in sorted({d[0] for d in data}):
        pts = [d for d in data if d[0] == problem_set]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for _, label, acc, cost in pts:
            ax.scatter(cost, acc, s=60)
            ax.annotate(label, (cost, acc), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("Average cost per problem (USD, log scale)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"Accuracy vs cost: {problem_set} set")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = os.path.join(out_dir, f"accuracy_vs_cost_{problem_set}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        made.append(path)
    return made


def main() -> None:
    rows = load_rows()
    if not rows:
        print(f"No runs found in {RESULTS}. Run bench/run_eval.py first.")
        return
    os.makedirs(OUT, exist_ok=True)
    db_path = os.path.join(OUT, "results.duckdb")
    if os.path.exists(db_path):
        os.remove(db_path)
    con = build_db(rows, db_path)

    sections = [("Leaderboard", LEADERBOARD), ("What repair and review changed", RESCUES),
                ("Hardest problem families", FAMILY_DIFFICULTY), ("Every failure", FAILURES)]
    report = ["# OptiPilot results analysis\n",
              f"Built from {len({r['run'] for r in rows})} benchmark runs "
              f"({con.execute('SELECT count(*) FROM runs').fetchone()[0]} latest attempts).\n"]
    for title, sql in sections:
        report += [f"## {title}\n", "```sql" + sql + "```\n", _md_table(con, sql)]
    for path in charts(con, OUT):
        report.append(f"![{os.path.basename(path)}]({os.path.basename(path)})\n")

    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("\n".join(report))
    print(_md_table(con, LEADERBOARD))
    print(f"Report: {os.path.join(OUT, 'report.md')}\nDatabase: {db_path}")


if __name__ == "__main__":
    main()
