"""! Collect Panda Lift or PickPlaceCan training data for world models into one HDF5 file.

Run from the repository root:
    python -m scripts.collect_data --episodes 20 --output results/panda_lift/data/lift_small.h5
State-only data for learned dynamics on ground-truth state (ablation a), much faster:
    python -m scripts.collect_data --state-only --episodes 100 --noise 0.6 --gripper-flip 0.05 \
        --output results/panda_lift/data/lift_state.h5
On-policy round: record the learned-model MPPI itself, then retrain on all the data:
    python -m scripts.collect_data --state-only --policies mppi --episodes 60 --seed-start 750 \
        --model-path results/panda_lift/models/state_dynamics.npz \
        --output results/panda_lift/data/lift_state_onpolicy1.h5
PickPlaceCan data, the same way with --env pick_place_can (400-step episodes):
    python -m scripts.collect_data --env pick_place_can --state-only --episodes 150 \
        --output results/pick_place_can/data/can_state.h5
Each policy gets its own block of reset seeds, starting at --seed-start. The held-out
benchmark seeds (1000-1049) are refused.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from envs.panda_lift.env import IMAGE_SIZE
from envs.panda_lift.goal import DEFAULT_CAMERAS
from world_model.data import DATA_ENVS, POLICIES, EpisodeWriter, check_seeds, collect_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect rollouts for world-model training.")
    parser.add_argument("--env", choices=DATA_ENVS, default="panda_lift")
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per policy.")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS))
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--noise", type=float, default=0.3, help="Action noise std for noisy_scripted.")
    parser.add_argument(
        "--gripper-flip", type=float, default=0.0,
        help="Per-step probability that noisy_scripted flips the gripper command (drops and re-grasps).",
    )
    parser.add_argument(
        "--model-path", type=Path,
        help="Learned dynamics for the mppi policy (on-policy rounds); analytical model if omitted.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-goal-images", action="store_true")
    parser.add_argument(
        "--state-only", action="store_true", help="Record state, cost and actions only (no cameras)."
    )
    parser.add_argument("--output", type=Path, help="Default: results/<env>/data/<env>.h5")
    args = parser.parse_args()
    if args.episodes < 1 or args.workers < 1:
        parser.error("--episodes and --workers must be positive")
    if args.output is None:
        args.output = Path(f"results/{args.env}/data/{args.env}.h5")

    jobs = [
        (args.seed_start + block * args.episodes + i, policy)
        for block, policy in enumerate(args.policies)
        for i in range(args.episodes)
    ]
    if args.model_path is not None and not args.model_path.exists():
        parser.error(f"--model-path {args.model_path} does not exist")
    try:
        check_seeds(seed for seed, _ in jobs)
    except ValueError as error:
        parser.error(str(error))

    cameras = () if args.state_only else tuple(args.cameras)
    collect = partial(
        collect_episode, env_name=args.env, cameras=cameras, image_size=args.size,
        noise=args.noise, gripper_flip=args.gripper_flip, goal_images=not args.no_goal_images,
        model_path=None if args.model_path is None else str(args.model_path),
    )
    print(f"Collecting {len(jobs)} episodes with {args.workers} workers", flush=True)
    # Episodes are written as they arrive; only a few numbers per episode stay in memory.
    # The file gets its final name only once complete, so a stopped run leaves no partial file.
    partial_path = args.output.with_name(args.output.name + ".partial")
    stats = []
    with EpisodeWriter(partial_path, cameras=cameras, image_size=args.size, noise=args.noise,
                       gripper_flip=args.gripper_flip, model_path=args.model_path, env_name=args.env) as writer, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for episode in pool.map(collect, *zip(*jobs)):
            writer.write(episode)
            stats.append((episode.policy, episode.success, episode.cost.mean(), episode.state[:, 7].any()))
            if len(stats) % 10 == 0 or len(stats) == len(jobs):
                print(f"{len(stats)}/{len(jobs)} episodes", flush=True)
    partial_path.replace(args.output)

    for policy in args.policies:
        group = [row for row in stats if row[0] == policy]
        print(
            f"{policy}: {sum(row[1] for row in group)}/{len(group)} successes, "
            f"mean cost {np.mean([row[2] for row in group]):.4f}, "
            f"grasped in {np.mean([row[3] for row in group]):.0%} of episodes"
        )
    size_mb = args.output.stat().st_size / 1e6
    print(f"Saved {len(stats)} episodes ({size_mb:.1f} MB) to {args.output}")


if __name__ == "__main__":
    main()
