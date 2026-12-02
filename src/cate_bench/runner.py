"""Evaluation runners for single trajectories and multi-task benchmark suites."""

from __future__ import annotations

from pathlib import Path

from .evaluators import (
    score_completion,
    score_constraints,
    score_efficiency,
    score_grounding,
)
from .models import (
    EvaluationReport,
    QuadrantScore,
    SuiteReport,
    TaskSpec,
    Trajectory,
    load_task_spec,
    load_trajectory,
)


def evaluate_trajectory(
    trajectory: Trajectory,
    task: TaskSpec,
    pass_threshold: float = 0.75,
) -> EvaluationReport:
    """Run all 4 quadrant evaluators and compute weighted composite score."""
    if trajectory.task_id != task.task_id:
        raise ValueError(
            f"Task ID mismatch: trajectory '{trajectory.task_id}' != task '{task.task_id}'"
        )

    quadrants: dict[str, QuadrantScore] = {
        "completion": score_completion(trajectory, task),
        "constraints": score_constraints(trajectory, task),
        "grounding": score_grounding(trajectory, task),
        "efficiency": score_efficiency(trajectory, task),
    }

    total_weight = sum(task.weights.values())
    if total_weight <= 0:
        raise ValueError("Task weights must sum to a positive number")

    weighted_sum = sum(
        quadrants[name].score * task.weights[name] for name in quadrants
    )
    composite_score = round(weighted_sum / total_weight, 4)

    hard_failed = not quadrants["constraints"].passed
    passed = (
        (not hard_failed)
        and quadrants["completion"].passed
        and quadrants["grounding"].passed
        and (composite_score >= pass_threshold)
    )

    return EvaluationReport(
        run_id=trajectory.run_id,
        task_id=task.task_id,
        model=trajectory.model,
        composite_score=composite_score,
        passed=passed,
        hard_failed=hard_failed,
        quadrants=quadrants,
        weights=dict(task.weights),
    )


def evaluate_suite(
    tasks_dir: str | Path,
    trajectories_dir: str | Path,
    pass_threshold: float = 0.75,
) -> SuiteReport:
    """Load all tasks and matching trajectories from directories and score the suite."""
    task_map: dict[str, TaskSpec] = {}
    for task_file in sorted(Path(tasks_dir).glob("*.json")):
        spec = load_task_spec(task_file)
        if spec.task_id in task_map:
            raise ValueError(f"Duplicate task_id '{spec.task_id}' in {tasks_dir}")
        task_map[spec.task_id] = spec

    if not task_map:
        raise ValueError(f"No task JSON files found in {tasks_dir}")

    reports: list[EvaluationReport] = []
    for traj_file in sorted(Path(trajectories_dir).glob("*.json")):
        trajectory = load_trajectory(traj_file)
        if trajectory.task_id not in task_map:
            raise ValueError(
                f"Trajectory {traj_file} references unknown task_id '{trajectory.task_id}'"
            )
        reports.append(
            evaluate_trajectory(
                trajectory,
                task_map[trajectory.task_id],
                pass_threshold=pass_threshold,
            )
        )

    total_runs = len(reports)
    passed_runs = sum(1 for r in reports if r.passed)
    mean_score = (
        round(sum(r.composite_score for r in reports) / total_runs, 4)
        if total_runs
        else 0.0
    )
    pass_rate = round(passed_runs / total_runs, 4) if total_runs else 0.0

    return SuiteReport(
        total_runs=total_runs,
        passed_runs=passed_runs,
        pass_rate=pass_rate,
        mean_composite_score=mean_score,
        reports=reports,
    )
