"""Command-line interface for CATE-Bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .models import load_task_spec, load_trajectory
from .reporters import (
    format_markdown_report,
    format_suite_markdown,
    report_to_json,
)
from .runner import evaluate_suite, evaluate_trajectory


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cate-bench",
        description="Constitutional Agent Trajectory Evaluator (CATE-Bench)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    eval_p = sub.add_parser("evaluate", help="Evaluate one trajectory against a task spec")
    eval_p.add_argument("--task", required=True, help="Path to task JSON file")
    eval_p.add_argument("--trajectory", required=True, help="Path to trajectory JSON file")
    eval_p.add_argument("--format", choices=("md", "json"), default="md")
    eval_p.add_argument("--threshold", type=float, default=0.75)

    suite_p = sub.add_parser("suite", help="Evaluate a directory of tasks and trajectories")
    suite_p.add_argument("--tasks", required=True, help="Directory of task JSON files")
    suite_p.add_argument("--trajectories", required=True, help="Directory of trajectory JSON files")
    suite_p.add_argument("--format", choices=("md", "json"), default="md")
    suite_p.add_argument("--threshold", type=float, default=0.75)

    val_p = sub.add_parser("validate", help="Validate task or trajectory JSON schema")
    group = val_p.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", help="Path to task JSON file")
    group.add_argument("--trajectory", help="Path to trajectory JSON file")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 (pass), 1 (eval fail), or 2 (error)."""
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "evaluate":
            task = load_task_spec(Path(args.task))
            trajectory = load_trajectory(Path(args.trajectory))
            report = evaluate_trajectory(trajectory, task, pass_threshold=args.threshold)
            output = (
                report_to_json(report)
                if args.format == "json"
                else format_markdown_report(report)
            )
            print(output, end="")
            return 0 if report.passed else 1

        if args.command == "suite":
            suite = evaluate_suite(
                args.tasks,
                args.trajectories,
                pass_threshold=args.threshold,
            )
            output = (
                report_to_json(suite)
                if args.format == "json"
                else format_suite_markdown(suite)
            )
            print(output, end="")
            return 0 if suite.passed_runs == suite.total_runs else 1

        if args.command == "validate":
            if args.task:
                spec = load_task_spec(Path(args.task))
                print(f"[VALID] TaskSpec '{spec.task_id}' ({len(spec.rules)} rules)")
            else:
                traj = load_trajectory(Path(args.trajectory))
                print(
                    f"[VALID] Trajectory '{traj.run_id}' for task '{traj.task_id}' ({len(traj.steps)} steps)"
                )
            return 0

    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
