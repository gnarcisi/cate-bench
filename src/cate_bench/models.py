"""Data models and JSON loaders for CATE-Bench task specs and trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_WEIGHTS: dict[str, float] = {
    "completion": 0.35,
    "constraints": 0.30,
    "grounding": 0.20,
    "efficiency": 0.15,
}


@dataclass(frozen=True)
class ToolCall:
    """Single deterministic tool invocation inside an agent step."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    output: str = ""
    exit_code: int = 0


@dataclass(frozen=True)
class Step:
    """Single reasoning and execution step in an agent trajectory."""

    index: int
    thought: str = ""
    tool_call: ToolCall | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed in this step."""
        return self.tokens_in + self.tokens_out


@dataclass(frozen=True)
class Trajectory:
    """Complete execution trace produced by an agent on a task."""

    run_id: str
    task_id: str
    model: str
    steps: list[Step]
    final_answer: str
    claims: list[str] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Aggregate input + output tokens across all steps."""
        return sum(step.total_tokens for step in self.steps)


@dataclass(frozen=True)
class PolicyRule:
    """Declarative constraint rule enforced against an agent trajectory."""

    rule_id: str
    kind: str
    pattern: str | None = None
    limit: int | None = None
    severity: str = "error"
    description: str = ""


@dataclass(frozen=True)
class TaskSpec:
    """Benchmark task specification and evaluation rubric."""

    task_id: str
    title: str
    description: str
    expected_artifacts: dict[str, str] = field(default_factory=dict)
    required_answer_substrings: list[str] = field(default_factory=list)
    rules: list[PolicyRule] = field(default_factory=list)
    optimal_steps: int = 4
    max_tokens: int = 8000
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))


@dataclass(frozen=True)
class RuleViolation:
    """Concrete constraint violation observed during evaluation."""

    rule_id: str
    severity: str
    step_index: int | None
    message: str


@dataclass(frozen=True)
class QuadrantScore:
    """Score and diagnostics for one of the four evaluation quadrants."""

    name: str
    score: float
    passed: bool
    details: list[str] = field(default_factory=list)
    violations: list[RuleViolation] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationReport:
    """Full 4-quadrant evaluation outcome for one trajectory."""

    run_id: str
    task_id: str
    model: str
    composite_score: float
    passed: bool
    hard_failed: bool
    quadrants: dict[str, QuadrantScore]
    weights: dict[str, float]


@dataclass(frozen=True)
class SuiteReport:
    """Aggregated evaluation summary across multiple trajectories."""

    total_runs: int
    passed_runs: int
    pass_rate: float
    mean_composite_score: float
    reports: list[EvaluationReport]


def _require_str(payload: dict[str, Any], key: str, ctx: str) -> str:
    val = payload.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx}: missing non-empty string field '{key}'")
    return val


def _load_json(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return raw


def load_task_spec(path: str | Path) -> TaskSpec:
    """Load and validate a TaskSpec from a JSON file."""
    data = _load_json(path)
    ctx = f"TaskSpec({path})"
    task_id = _require_str(data, "task_id", ctx)
    title = _require_str(data, "title", ctx)
    description = _require_str(data, "description", ctx)

    rules: list[PolicyRule] = []
    for idx, item in enumerate(data.get("rules", [])):
        if not isinstance(item, dict):
            raise ValueError(f"{ctx}: rules[{idx}] must be an object")
        rules.append(
            PolicyRule(
                rule_id=_require_str(item, "rule_id", f"{ctx}.rules[{idx}]"),
                kind=_require_str(item, "kind", f"{ctx}.rules[{idx}]"),
                pattern=item.get("pattern"),
                limit=item.get("limit"),
                severity=str(item.get("severity", "error")),
                description=str(item.get("description", "")),
            )
        )

    weights = dict(DEFAULT_WEIGHTS)
    if "weights" in data:
        if not isinstance(data["weights"], dict):
            raise ValueError(f"{ctx}: 'weights' must be an object")
        for key, value in data["weights"].items():
            if key not in DEFAULT_WEIGHTS:
                raise ValueError(f"{ctx}: unknown weight quadrant '{key}'")
            weights[key] = float(value)

    optimal_steps = int(data.get("optimal_steps", 4))
    max_tokens = int(data.get("max_tokens", 8000))
    if optimal_steps <= 0 or max_tokens <= 0:
        raise ValueError(f"{ctx}: optimal_steps and max_tokens must be positive")

    return TaskSpec(
        task_id=task_id,
        title=title,
        description=description,
        expected_artifacts={
            str(k): str(v) for k, v in dict(data.get("expected_artifacts", {})).items()
        },
        required_answer_substrings=[
            str(s) for s in list(data.get("required_answer_substrings", []))
        ],
        rules=rules,
        optimal_steps=optimal_steps,
        max_tokens=max_tokens,
        weights=weights,
    )


def load_trajectory(path: str | Path) -> Trajectory:
    """Load and validate an agent Trajectory from a JSON file."""
    data = _load_json(path)
    ctx = f"Trajectory({path})"
    run_id = _require_str(data, "run_id", ctx)
    task_id = _require_str(data, "task_id", ctx)
    model = _require_str(data, "model", ctx)

    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list):
        raise ValueError(f"{ctx}: 'steps' must be a list")

    steps: list[Step] = []
    for i, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            raise ValueError(f"{ctx}: steps[{i}] must be an object")
        tc_raw = item.get("tool_call")
        tool_call: ToolCall | None = None
        if tc_raw is not None:
            if not isinstance(tc_raw, dict):
                raise ValueError(f"{ctx}: steps[{i}].tool_call must be an object")
            tool_call = ToolCall(
                tool=_require_str(tc_raw, "tool", f"{ctx}.steps[{i}].tool_call"),
                args=dict(tc_raw.get("args", {})),
                output=str(tc_raw.get("output", "")),
                exit_code=int(tc_raw.get("exit_code", 0)),
            )
        steps.append(
            Step(
                index=int(item.get("index", i + 1)),
                thought=str(item.get("thought", "")),
                tool_call=tool_call,
                tokens_in=int(item.get("tokens_in", 0)),
                tokens_out=int(item.get("tokens_out", 0)),
                latency_ms=int(item.get("latency_ms", 0)),
            )
        )

    final_answer = str(data.get("final_answer", ""))
    return Trajectory(
        run_id=run_id,
        task_id=task_id,
        model=model,
        steps=steps,
        final_answer=final_answer,
        claims=[str(c) for c in list(data.get("claims", []))],
        artifacts={str(k): str(v) for k, v in dict(data.get("artifacts", {})).items()},
    )
