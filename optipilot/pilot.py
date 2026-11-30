"""
The OptiPilot workflow: formulate -> execute -> repair -> (optionally) review.

Three modes, so the benchmark can measure what each step adds:
  single   one generation, no feedback
  repair   on errors / non-optimal status, send the solver feedback back to the
           model and let it fix the code (up to ``max_attempts`` generations)
  review   repair, then one self-audit pass: the model re-reads the problem
           against its own solution and may revise the formulation
"""

from __future__ import annotations

from dataclasses import dataclass, field

from optipilot.llm import Conversation
from optipilot.sandbox import RunResult, run_code

MODES = ("single", "repair", "review")

REPAIR_PROMPT = """\
Your code was executed.
{feedback}
Find the cause, fix the model and return the complete corrected module."""

REVIEW_PROMPT = """\
Your code ran: status {status}, objective {objective}.
Solution: {solution}

Before this answer is accepted, audit it. Re-read the problem statement line by \
line and check every constraint, its direction (at least / at most / exactly), the \
units, the variable types and the objective sense against your model and the \
solution values above. If the model is correct, return the same code unchanged. If \
anything is wrong, return the corrected module."""


@dataclass
class Step:
    kind: str               # "generate" | "repair" | "review"
    formulation: str
    code: str
    result: RunResult


@dataclass
class PilotResult:
    final: Step | None
    steps: list[Step] = field(default_factory=list)
    error: str | None = None

    @property
    def objective(self) -> float | None:
        return self.final.result.objective if self.final and self.final.result.optimal else None


def _run_step(conv: Conversation, kind: str, prompt: str, steps: list[Step]) -> Step:
    reply = conv.ask(prompt)
    step = Step(kind, reply["formulation"], reply["code"], run_code(reply["code"]))
    steps.append(step)
    return step


def solve_problem(problem_text: str, mode: str = "review", max_attempts: int = 3,
                  conv: Conversation | None = None) -> PilotResult:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    conv = conv or Conversation()
    steps: list[Step] = []
    best: Step | None = None
    try:
        best = _run_step(conv, "generate", problem_text, steps)
        if mode == "single":
            return PilotResult(best, steps)

        while not best.result.optimal and len(steps) < max_attempts:
            best = _run_step(conv, "repair",
                             REPAIR_PROMPT.format(feedback=best.result.feedback()), steps)

        if mode == "review" and best.result.optimal:
            r = best.result
            reviewed = _run_step(conv, "review", REVIEW_PROMPT.format(
                status=r.status, objective=r.objective, solution=r.solution), steps)
            # A revised model gets one repair attempt if it no longer solves;
            # otherwise the pre-review answer stands.
            if not reviewed.result.optimal:
                reviewed = _run_step(conv, "repair",
                                     REPAIR_PROMPT.format(feedback=reviewed.result.feedback()), steps)
            if reviewed.result.optimal:
                best = reviewed
        return PilotResult(best, steps)
    except Exception as exc:  # API errors, refusals, malformed replies
        return PilotResult(best, steps, error=f"{type(exc).__name__}: {exc}")
