"""! Run the paired, held-out MPPI benchmark for a registered environment.

Run from the repository root:
    python -m scripts.benchmark --env panda_lift --workers 6
"""

import argparse
from pathlib import Path

from envs import get_spec
from mpc_baseline.benchmark import PLANNER_GROUPS, RESET_SEEDS, run_benchmark
from mpc_baseline.models import mpc_env_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the paired, held-out MPPI benchmark.")
    parser.add_argument("--env", choices=mpc_env_names(), default="panda_lift")
    parser.add_argument(
        "--output-dir", type=Path, help="Output directory (default: results/<env>/mppi-benchmark)."
    )
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent conditions.")
    parser.add_argument(
        "--episodes", type=int, default=len(RESET_SEEDS),
        help="Number of held-out reset seeds per condition and planner group.",
    )
    parser.add_argument(
        "--planner-groups", type=int, choices=range(1, len(PLANNER_GROUPS) + 1),
        default=len(PLANNER_GROUPS), help="Number of independent planner RNG groups.",
    )
    args = parser.parse_args()
    conditions = get_spec(args.env).conditions
    if not 1 <= args.episodes <= len(RESET_SEEDS):
        parser.error(f"--episodes must be between 1 and {len(RESET_SEEDS)}")
    if not 1 <= args.workers <= len(conditions):
        parser.error(f"--workers must be between 1 and {len(conditions)}")
    output_dir = args.output_dir or Path("results") / args.env / "mppi-benchmark"

    summary = run_benchmark(
        args.env,
        output_dir,
        reset_seeds=RESET_SEEDS[:args.episodes],
        groups=PLANNER_GROUPS[:args.planner_groups],
        workers=args.workers,
    )
    for entry in summary:
        print(
            f"{entry['condition']}: {entry['successes']}/{entry['episodes']} successes, "
            f"mean final distance {entry['mean_final_distance']:.4f}, "
            f"planning p50/p95 {entry['planning_p50_ms']:.3f}/{entry['planning_p95_ms']:.3f} ms "
            f"(control period {entry['control_period_ms']:g} ms)"
        )
    print(f"Saved benchmark in {output_dir}")


if __name__ == "__main__":
    main()
