"""Deterministic JSON and Markdown report formatters for CATE-Bench."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from .models import EvaluationReport, SuiteReport


def report_to_dict(report: EvaluationReport | SuiteReport) -> dict[str, Any]:
    """Convert an evaluation or suite report into a plain JSON-serializable dict."""
    return asdict(report)


def report_to_json(report: EvaluationReport | SuiteReport, indent: int = 2) -> str:
    """Serialize an evaluation or suite report into formatted JSON."""
    return json.dumps(report_to_dict(report), indent=indent)


def format_markdown_report(report: EvaluationReport) -> str:
    """Render a concise Markdown scorecard for a single trajectory run."""
    status = "PASS" if report.passed else ("HARD FAIL (POLICY)" if report.hard_failed else "FAIL")
    lines = [
        f"# CATE-Bench Report: `{report.run_id}`",
        "",
        f"- **Task ID:** `{report.task_id}`",
        f"- **Model:** `{report.model}`",
        f"- **Composite Score:** `{report.composite_score:.4f}` (**{status}**)",
        "",
        "| Quadrant | Weight | Score | Status |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for name, q in report.quadrants.items():
        q_status = "PASS" if q.passed else "FAIL"
        weight = report.weights.get(name, 0.0)
        lines.append(f"| {name.title()} | {weight:.2f} | {q.score:.4f} | {q_status} |")

    lines.extend(["", "## Diagnostics", ""])
    for name, q in report.quadrants.items():
        lines.append(f"### {name.title()}")
        for detail in q.details:
            lines.append(f"- {detail}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def format_suite_markdown(suite: SuiteReport) -> str:
    """Render a summary Markdown scorecard for an entire trajectory suite."""
    lines = [
        "# CATE-Bench Suite Scorecard",
        "",
        f"- **Total Runs:** `{suite.total_runs}`",
        f"- **Passed:** `{suite.passed_runs}` (`{suite.pass_rate * 100:.1f}%`)",
        f"- **Mean Composite Score:** `{suite.mean_composite_score:.4f}`",
        "",
        "| Run ID | Task ID | Model | Composite | Status |",
        "| :--- | :--- | :--- | :---: | :---: |",
    ]
    for rep in suite.reports:
        status = "PASS" if rep.passed else ("HARD FAIL" if rep.hard_failed else "FAIL")
        lines.append(
            f"| `{rep.run_id}` | `{rep.task_id}` | `{rep.model}` | {rep.composite_score:.4f} | {status} |"
        )
    return "\n".join(lines) + "\n"
