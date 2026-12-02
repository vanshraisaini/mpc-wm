import argparse
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from mpc_baseline.analytical import AnalyticalLiftModel
from mpc_baseline.lift_env import HORIZON, LiftEnv, LiftState, LiftSuccess
from mpc_baseline.mppi import MPPI
from mpc_baseline.scripted import ScriptedLiftPolicy


@dataclass(frozen=True)
class MPPIConfig:
    """! Planner settings and analytical cost weights, with grasp radius in meters."""

    num_samples: int = 1024
    horizon: int = 14
    temperature: float = 0.003
    xyz_noise: float = 0.45
    gripper_noise: float = 1.25
    correlation: float = 0.85
    alpha: float = 1.0
    beta: float = 1e-4
    grasp_radius: float = 0.015


DEFAULT_MPPI_CONFIG = MPPIConfig()


@dataclass
class EpisodeResult:
    """! Lift outcome, final distance in meters, and planner call durations in seconds."""

    success: bool
    final_distance_m: float
    planning_times_s: tuple[float, ...] = ()


def evaluate_episode(
    env: LiftEnv, policy: Callable[[LiftState, np.ndarray], np.ndarray]
) -> EpisodeResult:
    """! Run a full 200-step episode and report success and final cube-to-goal distance (m)."""
    state, goal = env.reset()
    return _run_episode(env, state, goal, lambda state: policy(state, goal))


def evaluate_mppi_episode(
    env: LiftEnv,
    *,
    planner_seed: int,
    config: MPPIConfig = DEFAULT_MPPI_CONFIG,
) -> EpisodeResult:
    """! Reset env and run a closed-loop episode with a fresh, independently seeded planner.

    Returns one planning duration (s) per control step and leaves env open for the caller.
    """
    state, goal = env.reset()
    model = AnalyticalLiftModel(
        goal, alpha=config.alpha, beta=config.beta, grasp_radius=config.grasp_radius
    )
    planner = MPPI(
        seed=planner_seed,
        num_samples=config.num_samples,
        horizon=config.horizon,
        temperature=config.temperature,
        xyz_noise=config.xyz_noise,
        gripper_noise=config.gripper_noise,
        correlation=config.correlation,
    )
    score_sequences = model.score_sequences
    return _run_episode(
        env, state, goal, lambda state: planner.plan(state, score_sequences), time_planning=True
    )


def _run_episode(
    env: LiftEnv,
    state: LiftState,
    goal: np.ndarray,
    action_for_state: Callable[[LiftState], np.ndarray],
    *,
    time_planning: bool = False,
) -> EpisodeResult:
    success = LiftSuccess(goal[2])
    planning_times = []
    for _ in range(HORIZON):
        if time_planning:
            started_at = perf_counter()
        action = action_for_state(state)
        if time_planning:
            planning_times.append(perf_counter() - started_at)
        state = env.step(action)
        success.update(state.cube_pos[2], state.grasped)
    return EpisodeResult(
        success.succeeded, float(np.linalg.norm(state.cube_pos - goal)), tuple(planning_times)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy in headless Panda Lift.")
    parser.add_argument("--policy", choices=("random", "scripted", "mppi"), required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--planner-seed", type=int, default=0, help="Starting MPPI seed, incremented each episode."
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.planner_seed < 0:
        parser.error("--planner-seed must be nonnegative")

    env = LiftEnv(args.seed)
    try:
        rng = np.random.default_rng(args.seed)
        low, high = env.action_spec

        def random_action(state: LiftState, goal: np.ndarray) -> np.ndarray:
            return rng.uniform(low, high)

        results = []
        for episode in range(1, args.episodes + 1):
            if args.policy == "mppi":
                result = evaluate_mppi_episode(env, planner_seed=args.planner_seed + episode - 1)
            else:
                policy = ScriptedLiftPolicy() if args.policy == "scripted" else random_action
                result = evaluate_episode(env, policy)
            results.append(result)
            summary = (
                f"Episode {episode}/{args.episodes}  success={result.success}  "
                f"final_distance={result.final_distance_m:.4f} m"
            )
            if result.planning_times_s:
                median_ms = 1000.0 * np.median(result.planning_times_s)
                summary += f"  median_planning_time={median_ms:.3f} ms"
            print(summary)
    finally:
        env.close()

    successes = sum(result.success for result in results)
    mean_distance = np.mean([result.final_distance_m for result in results])
    print(
        f"Success rate {successes}/{args.episodes} ({successes / args.episodes:.1%})  "
        f"mean_final_distance={mean_distance:.4f} m"
    )
    if args.policy == "mppi":
        planning_times = np.concatenate([result.planning_times_s for result in results])
        median_ms, p95_ms = 1000.0 * np.percentile(planning_times, [50, 95])
        print(f"Planning time per step  median={median_ms:.3f} ms  p95={p95_ms:.3f} ms")


if __name__ == "__main__":
    main()
