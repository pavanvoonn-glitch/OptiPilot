"""
Claude client: asks for a formulation plus runnable PuLP code as structured JSON.

Conversations are kept as full Messages API histories. The assistant's content
blocks are appended back unchanged (including thinking blocks), as the API
requires for multi-turn requests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import anthropic

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens (input, output), for cost reporting only.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}

SYSTEM_PROMPT = """\
You are an operations research engineer. You turn a business problem written in \
plain English into a mathematical optimization model and implement it in Python \
with PuLP 2.x.

Write a complete Python module that defines a function `solve()`. It must:
- take every number from the problem statement; do not invent data,
- choose variable types the statement implies (whole units, yes/no decisions, \
fractional amounts),
- solve with `pulp.PULP_CBC_CMD(msg=0)`,
- return {"status": pulp.LpStatus[prob.status], "objective": pulp.value(prob.objective), \
"solution": {variable_name: value}}.
The module must not read input, files, environment variables or the network, and \
must not print anything.

Respond with JSON: "formulation" is a short statement of the decision variables, \
objective and constraints; "code" is the full module source."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "formulation": {"type": "string"},
        "code": {"type": "string"},
    },
    "required": ["formulation", "code"],
    "additionalProperties": False,
}


class ModelRefusal(RuntimeError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, u) -> None:
        self.calls += 1
        self.input_tokens += (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) \
            + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        self.output_tokens += u.output_tokens or 0

    def cost_usd(self, model: str) -> float | None:
        if model not in PRICES:
            return None
        pin, pout = PRICES[model]
        return (self.input_tokens * pin + self.output_tokens * pout) / 1e6


@dataclass
class Conversation:
    model: str = DEFAULT_MODEL
    effort: str = "high"
    messages: list = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    client: anthropic.Anthropic | None = None

    def ask(self, user_text: str) -> dict:
        """Send a user turn, return the parsed {"formulation", "code"} reply."""
        self.client = self.client or anthropic.Anthropic()
        self.messages.append({"role": "user", "content": user_text})
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=self.messages,
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
            },
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        self.usage.add(response.usage)
        if response.stop_reason == "refusal":
            raise ModelRefusal(getattr(response.stop_details, "explanation", None) or "refused")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("response hit max_tokens before finishing")
        self.messages.append({"role": "assistant", "content": response.content})
        text = "".join(b.text for b in response.content if b.type == "text")
        return json.loads(text)
