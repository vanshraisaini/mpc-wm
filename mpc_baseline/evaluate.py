import argparse
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mpc_baseline.lift_env import HORIZON, LiftEnv, LiftState, LiftSuccess
from mpc_baseline.scripted import ScriptedLiftPolicy


@dataclass
class EpisodeResult:
    success: bool
    final_distance_m: float


def evaluate_episode(
    env: LiftEnv, policy: Callable[[LiftState, np.ndarray], np.ndarray]
) -> EpisodeResult:
    """! Run a full 200-step episode and report success and final cube-to-goal distance (m)."""
    state, goal = env.reset()
    success = LiftSuccess(goal[2])
    for _ in range(HORIZON):
        state = env.step(policy(state, goal))
        success.update(state.cube_pos[2], state.grasped)
    return EpisodeResult(success.succeeded, float(np.linalg.norm(state.cube_pos - goal)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy in headless Panda Lift.")
    parser.add_argument("--policy", choices=("random", "scripted"), required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    env = LiftEnv(args.seed)
    try:
        rng = np.random.default_rng(args.seed)
        low, high = env.action_spec

        def random_action(state: LiftState, goal: np.ndarray) -> np.ndarray:
            return rng.uniform(low, high)

        results = []
        for episode in range(1, args.episodes + 1):
            policy = ScriptedLiftPolicy() if args.policy == "scripted" else random_action
            result = evaluate_episode(env, policy)
            results.append(result)
            print(
                f"Episode {episode}/{args.episodes}  success={result.success}  "
                f"final_distance={result.final_distance_m:.4f} m"
            )
    finally:
        env.close()

    successes = sum(result.success for result in results)
    mean_distance = np.mean([result.final_distance_m for result in results])
    print(
        f"Success rate {successes}/{args.episodes} ({successes / args.episodes:.1%})  "
        f"mean_final_distance={mean_distance:.4f} m"
    )


if __name__ == "__main__":
    main()
