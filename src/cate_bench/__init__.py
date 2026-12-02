"""CATE-Bench: Constitutional Agent Trajectory Evaluator."""

from .evaluators import (
    score_completion,
    score_constraints,
    score_efficiency,
    score_grounding,
)
from .models import (
    EvaluationReport,
    PolicyRule,
    QuadrantScore,
    RuleViolation,
    Step,
    SuiteReport,
    TaskSpec,
    ToolCall,
    Trajectory,
    load_task_spec,
    load_trajectory,
)
from .reporters import (
    format_markdown_report,
    format_suite_markdown,
    report_to_dict,
    report_to_json,
)
from .runner import evaluate_suite, evaluate_trajectory

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "EvaluationReport",
    "PolicyRule",
    "QuadrantScore",
    "RuleViolation",
    "Step",
    "SuiteReport",
    "TaskSpec",
    "ToolCall",
    "Trajectory",
    "evaluate_suite",
    "evaluate_trajectory",
    "format_markdown_report",
    "format_suite_markdown",
    "load_task_spec",
    "load_trajectory",
    "report_to_dict",
    "report_to_json",
    "score_completion",
    "score_constraints",
    "score_efficiency",
    "score_grounding",
]
