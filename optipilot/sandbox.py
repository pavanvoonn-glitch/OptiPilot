"""
Run model-generated optimization code in a separate Python process.

The generated module must define ``solve()`` returning a dict with
``status``, ``objective`` and ``solution``. The child process gets a temporary
working directory, a stripped environment (no API keys), and a hard timeout.

This is isolation against accidents (infinite loops, stray files, leaked
secrets), not a security boundary: run OptiPilot inside a container when
executing code you do not trust.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

MARKER = "__OPTIPILOT_RESULT__"

_RUNNER = f"""
import json, math, traceback, sys
sys.path.insert(0, ".")
try:
    import model
    if not hasattr(model, "solve"):
        raise AttributeError("generated code does not define a solve() function")
    out = model.solve()
    if not isinstance(out, dict):
        raise TypeError(f"solve() must return a dict, got {{type(out).__name__}}")
    obj = out.get("objective")
    obj = None if obj is None else float(obj)
    payload = {{
        "ok": True,
        "status": str(out.get("status")),
        "objective": None if obj is None or math.isnan(obj) else obj,
        "solution": {{str(k): (float(v) if isinstance(v, (int, float)) else str(v))
                      for k, v in (out.get("solution") or {{}}).items()}},
    }}
except Exception:
    payload = {{"ok": False, "error": traceback.format_exc(limit=6)}}
print("{MARKER}" + json.dumps(payload))
"""

# Environment variables the child keeps; everything else (API keys, tokens) is dropped.
_KEEP_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")


@dataclass
class RunResult:
    ok: bool
    status: str | None = None
    objective: float | None = None
    solution: dict = field(default_factory=dict)
    error: str | None = None
    stdout_tail: str = ""

    @property
    def optimal(self) -> bool:
        return self.ok and self.status == "Optimal" and self.objective is not None

    def feedback(self) -> str:
        """Plain-language description of the run, for the repair prompt."""
        if not self.ok:
            return f"The code raised an error:\n{self.error}"
        if self.status != "Optimal":
            return (f"The solver finished with status '{self.status}', not 'Optimal'. "
                    "This usually means a constraint is wrong (Infeasible) or a bound "
                    "or constraint is missing (Unbounded).")
        if self.objective is None:
            return "solve() returned status Optimal but no numeric 'objective'."
        return f"Status Optimal, objective = {self.objective}."


def run_code(code: str, timeout: float = 60.0) -> RunResult:
    with tempfile.TemporaryDirectory(prefix="optipilot_") as tmp:
        with open(os.path.join(tmp, "model.py"), "w") as f:
            f.write(code)
        with open(os.path.join(tmp, "runner.py"), "w") as f:
            f.write(_RUNNER)
        env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
        try:
            proc = subprocess.run(
                [sys.executable, "runner.py"], cwd=tmp, env=env,
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return RunResult(ok=False, error=f"Timed out after {timeout:.0f} s.")

    out = proc.stdout
    line = next((l for l in reversed(out.splitlines()) if l.startswith(MARKER)), None)
    if line is None:
        err = (proc.stderr or out)[-2000:]
        return RunResult(ok=False, error=f"The process exited without a result:\n{err}")
    data = json.loads(line[len(MARKER):])
    if not data["ok"]:
        return RunResult(ok=False, error=data["error"])
    return RunResult(ok=True, status=data["status"], objective=data["objective"],
                     solution=data["solution"], stdout_tail=out[-500:])


def matches(objective: float | None, truth: float, rel_tol: float = 1e-4) -> bool:
    return objective is not None and math.isclose(objective, truth, rel_tol=rel_tol, abs_tol=1e-4)
