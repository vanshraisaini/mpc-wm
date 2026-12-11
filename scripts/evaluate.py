"""! Evaluate a policy in a registered environment, optionally saving one MP4 per episode.

Run from the repository root:
    python -m scripts.evaluate --env panda_lift --policy mppi --episodes 3 --seed 0
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from envs import env_names, get_spec
from envs.policies import random_policy, scripted_policy
from envs.rollout import run_episode
from mpc_baseline.models import get_mpc_setup, mpc_env_names, parse_model_kwargs
from mpc_baseline.policy import mppi_policy

POLICY_NAMES = ("random", "scripted", "mppi")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy in a headless environment.")
    parser.add_argument("--env", choices=env_names(), default="panda_lift")
    parser.add_argument("--policy", choices=POLICY_NAMES, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="Simulator reset seed.")
    parser.add_argument(
        "--planner-seed", type=int, default=0, help="Starting MPPI seed, incremented each episode."
    )
    parser.add_argument("--video-dir", type=Path, help="Save one MP4 per episode to this directory.")
    parser.add_argument("--camera", help="Camera for MP4 export (default: the env's first camera).")
    parser.add_argument(
        "--model-path", type=Path, help="With --policy mppi, plan with this learned dynamics model."
    )
    parser.add_argument("--uncertainty-weight", type=float, help="Ensemble disagreement penalty.")
    parser.add_argument(
        "--model-kwarg", nargs="+", default=[], metavar="NAME=VALUE",
        help="Override cost model settings, for example goal_weight=0.3 cost_weight=1.",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.planner_seed < 0:
        parser.error("--planner-seed must be nonnegative")
    spec = get_spec(args.env)
    if args.policy == "scripted" and spec.make_scripted_policy is None:
        parser.error(f"{args.env} has no scripted policy")
    if args.policy == "mppi" and args.env not in mpc_env_names():
        parser.error(f"{args.env} has no MPC setup in mpc_baseline.models")

    if args.video_dir is not None:
        from imageio.v2 import get_writer

        args.video_dir.mkdir(parents=True, exist_ok=True)

    setup = None
    if args.policy == "mppi":
        setup = get_mpc_setup(
            args.env, args.model_path, args.uncertainty_weight, parse_model_kwargs(parser, args.model_kwarg)
        )
    env_kwargs = {} if setup is None else dict(setup.env_kwargs)
    env = spec.make_env(args.seed, offscreen=args.video_dir is not None, **env_kwargs)
    camera = args.camera or env.cameras[0]
    if camera not in env.cameras:
        env.close()
        parser.error(f"--camera must be one of {env.cameras}")
    try:
        rng = np.random.default_rng(args.seed)
        results = []
        for episode in range(1, args.episodes + 1):
            planner_seed = args.planner_seed + episode - 1
            if args.policy == "mppi":
                make_policy = mppi_policy(setup, planner_seed=planner_seed)
            elif args.policy == "scripted":
                make_policy = scripted_policy(spec)
            else:
                make_policy = random_policy(env, rng)

            video_path = None
            on_step = None
            with ExitStack() as resources:
                if args.video_dir is not None:
                    name = f"{args.env}-{args.policy}-seed-{args.seed}"
                    if args.policy == "mppi":
                        name += f"-planner-{planner_seed}"
                    video_path = args.video_dir / f"{name}-episode-{episode:03d}.mp4"
                    writer = resources.enter_context(get_writer(
                        video_path, fps=env.control_freq, output_params=["-movflags", "+faststart"]
                    ))
                    on_step = lambda transition: writer.append_data(env.render_frame(camera))
                result = run_episode(env, make_policy, on_step=on_step)
            results.append(result)

            summary = (
                f"Episode {episode}/{args.episodes}  success={result.success}  "
                f"final_distance={result.final_distance:.4f}"
            )
            if args.policy == "mppi":
                summary += f"  median_planning_time={1000.0 * np.median(result.policy_times_s):.3f} ms"
            print(summary)
            if video_path is not None:
                print(f"Saved video to {video_path}")
    finally:
        env.close()

    successes = sum(result.success for result in results)
    mean_distance = np.mean([result.final_distance for result in results])
    print(
        f"Success rate {successes}/{args.episodes} ({successes / args.episodes:.1%})  "
        f"mean_final_distance={mean_distance:.4f}"
    )
    if args.policy == "mppi":
        planning_times = np.concatenate([result.policy_times_s for result in results])
        median_ms, p95_ms = 1000.0 * np.percentile(planning_times, [50, 95])
        print(f"Planning time per step  median={median_ms:.3f} ms  p95={p95_ms:.3f} ms")


if __name__ == "__main__":
    main()
