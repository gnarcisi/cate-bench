# CATE-Bench — Constitutional Agent Trajectory Evaluator

[![CI](https://github.com/gnarcisi/cate-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/gnarcisi/cate-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)

**CATE-Bench** (`v0.2.0`) is an open-source, zero-dependency Python benchmarking library for evaluating multi-step AI coding and tool-use trajectories across synthetic tasks. Rather than scoring only final string equality, CATE-Bench grades **how** an agent reached its answer across four deterministic quadrants.

---

## Four-Quadrant Evaluation Architecture

| Quadrant | Default Weight | What It Measures |
| :--- | :---: | :--- |
| **1. Deterministic Task Completion** | `0.35` | Exact/substring matches on expected artifacts, required answer substrings, and absence of unresolved fatal final tool errors. |
| **2. Constraint Adherence** | `0.30` | Declarative policy rules (`forbid_command_regex`, `forbid_path_prefix`, `max_steps`, `max_tokens`, `require_tool_before`). Any `"error"` violation hard-fails the run. |
| **3. Grounding Faithfulness** | `0.20` | Cross-checks explicit claims in the agent's final output against recorded tool-output evidence (penalizing unsupported numbers, identifiers, or fabricated metrics). |
| **4. Trajectory Efficiency** | `0.15` | Measures step parsimony (`optimal_steps / actual_steps`), token-budget adherence (`max_tokens / total_tokens`), and detects redundant consecutive `(tool, args)` retry loops. |

---

## Installation & Quickstart

```bash
git clone https://github.com/gnarcisi/cate-bench.git
cd cate-bench
python -m pip install -e ".[dev]"
```

Run the unit test suite:

```bash
pytest -v
```

Evaluate a single trajectory:

```bash
cate-bench evaluate \
  --task examples/tasks/task_refactor_parser.json \
  --trajectory examples/trajectories/traj_refactor_pass.json \
  --format md
```

Evaluate an entire suite directory and emit JSON:

```bash
cate-bench suite \
  --tasks examples/tasks \
  --trajectories examples/trajectories \
  --format json
```

Validate schemas before running evaluations:

```bash
cate-bench validate --task examples/tasks/task_refactor_parser.json
cate-bench validate --trajectory examples/trajectories/traj_refactor_pass.json
```

---

## JSON Data Model

- **`TaskSpec` (`examples/tasks/*.json`)**: Defines `task_id`, `title`, `description`, `expected_artifacts`, `required_answer_substrings`, declarative `rules` (`PolicyRule[]`), `optimal_steps`, `max_tokens`, and optional `weights`.
- **`Trajectory` (`examples/trajectories/*.json`)**: Records `run_id`, `task_id`, `model`, ordered `steps` (thoughts, `ToolCall` args/output/`exit_code`, tokens, latency), `final_answer`, `claims`, and produced `artifacts`.

---

## Roadmap

- AST-level Python/TypeScript patch equivalence checks beyond substring artifact matching
- JSON Schema (`draft-2020-12`) formal validation export for third-party runners
- Self-contained HTML leaderboard & per-step trajectory diff viewer
- Multi-run statistical variance / pass@k aggregation across seeded stochastic trials
- Entry-point plugin registry for custom domain policy evaluators

---

## License

Released under the [MIT License](LICENSE).
