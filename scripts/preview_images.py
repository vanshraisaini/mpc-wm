"""! Save a grid of Panda Lift camera observations from one scripted episode, to check them by eye.

Run from the repository root:
    python -m scripts.preview_images --cameras agentview robot0_eye_in_hand
"""

import argparse
from pathlib import Path

import numpy as np

from envs.panda_lift import LiftEnv, ScriptedLiftPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Save camera observations from a scripted episode.")
    parser.add_argument("--cameras", nargs="+", default=["agentview"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=84)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 30, 60, 90, 120])
    parser.add_argument("--output", type=Path, default=Path("results/panda_lift/image_preview.png"))
    args = parser.parse_args()

    from imageio.v2 import imwrite

    env = LiftEnv(args.seed, image_cameras=tuple(args.cameras), image_size=args.size)
    try:
        state, goal = env.reset()
        policy = ScriptedLiftPolicy(goal)
        frames = {0: state.images}
        for step in range(1, max(args.steps) + 1):
            state = env.step(policy(state))
            if step in args.steps:
                frames[step] = state.images
    finally:
        env.close()

    # One row per camera, one column per saved step, upscaled 4x for viewing.
    grid = np.concatenate([
        np.concatenate([frames[step][camera] for step in args.steps], axis=1)
        for camera in args.cameras
    ], axis=0)
    grid = grid.repeat(4, axis=0).repeat(4, axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    imwrite(args.output, grid)
    print(f"Saved {len(args.cameras)} camera(s) x steps {args.steps} to {args.output}")
    print(f"Proprioception at the last step: {np.round(state.proprio, 4)}")


if __name__ == "__main__":
    main()
