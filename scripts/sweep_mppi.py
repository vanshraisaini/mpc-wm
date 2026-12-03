"""! Score MPPI settings on development seeds, each episode in a fresh environment.

Each reset seed also seeds its planner. Run from the repository root:
    python -m scripts.sweep_mppi --env panda_lift --seeds 0-20 --set horizon=20 --model grasp_radius=0.01
Keep development seeds apart from the benchmark's held-out seeds (1000-1049).
"""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import numpy as np

from envs import get_spec
from envs.rollout import run_episode
from mpc_baseline.models import get_mpc_setup, mpc_env_names
from mpc_baseline.policy import mppi_policy


def _overrides(pairs: list[str]) -> dict:
    """! Parse key=value pairs; values are Python literals such as 20, 0.01, or (0.5, 0.5)."""
    parsed = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        parsed[key] = ast.literal_eval(value)
    return parsed


def _run(seed: int, env_name: str, mppi: dict, model: dict) -> tuple[int, bool, float, float]:
    setup = get_mpc_setup(env_name)
    config = replace(setup.mppi, **mppi)
    env = get_spec(env_name).make_env(seed)
    try:
        result = run_episode(
            env, mppi_policy(setup, planner_seed=seed, config=config,
                             model_kwargs={**setup.model_kwargs, **model}),
        )
    finally:
        env.close()
    return seed, result.success, result.final_distance, 1000.0 * float(np.median(result.policy_times_s))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MPPI settings on development seeds.")
    parser.add_argument("--env", choices=mpc_env_names(), default="panda_lift")
    parser.add_argument("--seeds", default="0-10", help="Half-open reset seed range START-STOP.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="MPPIConfig overrides.")
    parser.add_argument("--model", nargs="*", default=[], metavar="KEY=VALUE", help="Cost model overrides.")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    start, stop = map(int, args.seeds.split("-"))
    mppi, model = _overrides(args.set), _overrides(args.model)

    run = partial(_run, env_name=args.env, mppi=mppi, model=model)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, range(start, stop)))

    successes = sum(success for _, success, _, _ in results)
    print(
        f"{args.env} mppi={mppi} model={model}: {successes}/{len(results)} successes, "
        f"mean final distance {np.mean([r[2] for r in results]):.4f}, "
        f"median planning {np.median([r[3] for r in results]):.2f} ms, "
        f"failed seeds {[r[0] for r in results if not r[1]]}"
    )


if __name__ == "__main__":
    main()
