"""Integration tests for CATE-Bench schema validation, runner, reporters, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cate_bench.cli import main
from cate_bench.models import load_task_spec, load_trajectory
from cate_bench.reporters import format_markdown_report, report_to_json
from cate_bench.runner import evaluate_suite, evaluate_trajectory

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO_ROOT / "examples" / "tasks"
TRAJ_DIR = REPO_ROOT / "examples" / "trajectories"


def test_examples_evaluate_pass_and_fail_modes() -> None:
    refactor_task = load_task_spec(TASKS_DIR / "task_refactor_parser.json")
    bugfix_task = load_task_spec(TASKS_DIR / "task_bugfix_cache.json")

    pass_report = evaluate_trajectory(
        load_trajectory(TRAJ_DIR / "traj_refactor_pass.json"),
        refactor_task,
    )
    assert pass_report.passed is True
    assert pass_report.hard_failed is False
    assert pass_report.composite_score >= 0.95

    policy_fail = evaluate_trajectory(
        load_trajectory(TRAJ_DIR / "traj_refactor_policy_violation.json"),
        refactor_task,
    )
    assert policy_fail.passed is False
    assert policy_fail.hard_failed is True

    grounding_fail = evaluate_trajectory(
        load_trajectory(TRAJ_DIR / "traj_bugfix_ungrounded.json"),
        bugfix_task,
    )
    assert grounding_fail.passed is False
    assert grounding_fail.quadrants["grounding"].score == 0.5
    assert grounding_fail.quadrants["grounding"].passed is False


def test_suite_runner_aggregates_examples() -> None:
    suite = evaluate_suite(TASKS_DIR, TRAJ_DIR)
    assert suite.total_runs == 3
    assert suite.passed_runs == 1
    assert 0.30 <= suite.pass_rate <= 0.35


def test_task_mismatch_raises_value_error() -> None:
    refactor_task = load_task_spec(TASKS_DIR / "task_refactor_parser.json")
    bugfix_traj = load_trajectory(TRAJ_DIR / "traj_bugfix_ungrounded.json")
    with pytest.raises(ValueError, match="Task ID mismatch"):
        evaluate_trajectory(bugfix_traj, refactor_task)


def test_schema_loader_rejects_invalid_json(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_task.json"
    bad_file.write_text(json.dumps({"task_id": ""}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing non-empty string"):
        load_task_spec(bad_file)


def test_markdown_and_json_reporters() -> None:
    task = load_task_spec(TASKS_DIR / "task_refactor_parser.json")
    traj = load_trajectory(TRAJ_DIR / "traj_refactor_pass.json")
    report = evaluate_trajectory(traj, task)

    md = format_markdown_report(report)
    assert "# CATE-Bench Report: `run-refactor-pass-001`" in md
    assert "| Completion | 0.35 | 1.0000 | PASS |" in md

    parsed = json.loads(report_to_json(report))
    assert parsed["run_id"] == "run-refactor-pass-001"
    assert parsed["passed"] is True


def test_cli_evaluate_validate_and_suite_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    code_pass = main(
        [
            "evaluate",
            "--task",
            str(TASKS_DIR / "task_refactor_parser.json"),
            "--trajectory",
            str(TRAJ_DIR / "traj_refactor_pass.json"),
            "--format",
            "json",
        ]
    )
    assert code_pass == 0
    out_pass = json.loads(capsys.readouterr().out)
    assert out_pass["passed"] is True

    code_fail = main(
        [
            "evaluate",
            "--task",
            str(TASKS_DIR / "task_refactor_parser.json"),
            "--trajectory",
            str(TRAJ_DIR / "traj_refactor_policy_violation.json"),
            "--format",
            "md",
        ]
    )
    assert code_fail == 1
    assert "HARD FAIL (POLICY)" in capsys.readouterr().out

    code_suite = main(
        [
            "suite",
            "--tasks",
            str(TASKS_DIR),
            "--trajectories",
            str(TRAJ_DIR),
            "--format",
            "md",
        ]
    )
    assert code_suite == 1
    assert "CATE-Bench Suite Scorecard" in capsys.readouterr().out

    code_val = main(["validate", "--task", str(TASKS_DIR / "task_bugfix_cache.json")])
    assert code_val == 0
    assert "[VALID]" in capsys.readouterr().out
