"""! Collect Panda Lift training data for the latent world model into one HDF5 file.

Run from the repository root:
    python -m scripts.collect_data --episodes 20 --output results/panda_lift/data/lift_small.h5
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
from world_model.data import POLICIES, check_seeds, collect_episode, write_episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Panda Lift rollouts for world-model training.")
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per policy.")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS))
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--noise", type=float, default=0.3, help="Action noise std for noisy_scripted.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-goal-images", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/panda_lift/data/lift.h5"))
    args = parser.parse_args()
    if args.episodes < 1 or args.workers < 1:
        parser.error("--episodes and --workers must be positive")

    jobs = [
        (args.seed_start + block * args.episodes + i, policy)
        for block, policy in enumerate(args.policies)
        for i in range(args.episodes)
    ]
    try:
        check_seeds(seed for seed, _ in jobs)
    except ValueError as error:
        parser.error(str(error))

    collect = partial(
        collect_episode, cameras=tuple(args.cameras), image_size=args.size,
        noise=args.noise, goal_images=not args.no_goal_images,
    )
    print(f"Collecting {len(jobs)} episodes with {args.workers} workers", flush=True)
    episodes = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for episode in pool.map(collect, *zip(*jobs)):
            episodes.append(episode)
            if len(episodes) % 10 == 0 or len(episodes) == len(jobs):
                print(f"{len(episodes)}/{len(jobs)} episodes", flush=True)

    write_episodes(args.output, episodes, cameras=args.cameras, image_size=args.size, noise=args.noise)
    for policy in args.policies:
        group = [ep for ep in episodes if ep.policy == policy]
        successes = sum(ep.success for ep in group)
        print(
            f"{policy}: {successes}/{len(group)} successes, "
            f"mean cost {np.mean([ep.cost.mean() for ep in group]):.4f}, "
            f"grasped in {np.mean([ep.state[:, 7].any() for ep in group]):.0%} of episodes"
        )
    size_mb = args.output.stat().st_size / 1e6
    print(f"Saved {len(episodes)} episodes ({size_mb:.1f} MB) to {args.output}")


if __name__ == "__main__":
    main()
