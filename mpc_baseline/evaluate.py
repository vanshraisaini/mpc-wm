import argparse
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from mpc_baseline.analytical import AnalyticalLiftModel
from mpc_baseline.lift_env import CONTROL_FREQ, HORIZON, LiftEnv, LiftState, LiftSuccess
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
    env: LiftEnv,
    policy: Callable[[LiftState, np.ndarray], np.ndarray],
    *,
    on_step: Callable[[], None] | None = None,
) -> EpisodeResult:
    """! Run a full 200-step episode and report success and final cube-to-goal distance (m).

    The optional on_step callback runs after each simulation step.
    """
    state, goal = env.reset()
    return _run_episode(env, state, goal, lambda state: policy(state, goal), on_step=on_step)


def evaluate_mppi_episode(
    env: LiftEnv,
    *,
    planner_seed: int,
    config: MPPIConfig = DEFAULT_MPPI_CONFIG,
    on_step: Callable[[], None] | None = None,
) -> EpisodeResult:
    """! Reset env and run a closed-loop episode with a fresh, independently seeded planner.

    Returns one planning duration (s) per control step. The optional on_step callback
    runs outside the planner timer, after each simulation step.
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
        env, state, goal, lambda state: planner.plan(state, score_sequences),
        time_planning=True, on_step=on_step,
    )


def _run_episode(
    env: LiftEnv,
    state: LiftState,
    goal: np.ndarray,
    action_for_state: Callable[[LiftState], np.ndarray],
    *,
    time_planning: bool = False,
    on_step: Callable[[], None] | None = None,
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
        if on_step is not None:
            on_step()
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
    parser.add_argument("--video-dir", type=Path, help="Save one MP4 per episode to this directory.")
    parser.add_argument(
        "--camera", choices=("sideview", "agentview", "frontview"), default="sideview",
        help="Camera for MP4 export (default: sideview).",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.planner_seed < 0:
        parser.error("--planner-seed must be nonnegative")

    if args.video_dir is not None:
        from imageio.v2 import get_writer

        args.video_dir.mkdir(parents=True, exist_ok=True)

    env = LiftEnv(args.seed, offscreen=args.video_dir is not None)
    try:
        rng = np.random.default_rng(args.seed)
        low, high = env.action_spec

        def random_action(state: LiftState, goal: np.ndarray) -> np.ndarray:
            return rng.uniform(low, high)

        results = []
        for episode in range(1, args.episodes + 1):
            planner_seed = args.planner_seed + episode - 1
            video_path = None
            on_step = None
            with ExitStack() as resources:
                if args.video_dir is not None:
                    name = f"{args.policy}-seed-{args.seed}"
                    if args.policy == "mppi":
                        name += f"-planner-{planner_seed}"
                    video_path = args.video_dir / f"{name}-episode-{episode:03d}.mp4"
                    writer = resources.enter_context(
                        get_writer(video_path, fps=CONTROL_FREQ, output_params=["-movflags", "+faststart"])
                    )

                    def record_frame() -> None:
                        writer.append_data(env.render_frame(args.camera))

                    on_step = record_frame

                if args.policy == "mppi":
                    result = evaluate_mppi_episode(env, planner_seed=planner_seed, on_step=on_step)
                else:
                    policy = ScriptedLiftPolicy() if args.policy == "scripted" else random_action
                    result = evaluate_episode(env, policy, on_step=on_step)
            results.append(result)
            summary = (
                f"Episode {episode}/{args.episodes}  success={result.success}  "
                f"final_distance={result.final_distance_m:.4f} m"
            )
            if result.planning_times_s:
                median_ms = 1000.0 * np.median(result.planning_times_s)
                summary += f"  median_planning_time={median_ms:.3f} ms"
            print(summary)
            if video_path is not None:
                print(f"Saved video to {video_path}")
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
