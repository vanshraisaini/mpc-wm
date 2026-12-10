"""! Train the DINOv2 cube readout for the DINOv2 state planner (world_model.dino_state).

Run from the repository root, reusing the DINOv2 features cached by train_latent_world_model
and a learned state dynamics model from train_state_dynamics:
    python -m scripts.train_dino_readout --features results/panda_lift/models/dino_wm \
        --data results/panda_lift/data/lift_images.h5 results/panda_lift/data/lift_images_offset.h5 \
        --dynamics results/panda_lift/models/ms.npz --output results/panda_lift/models/dino_state
Pass --data in the same order as when the features were encoded. Every 10th episode is
held back to report how well the readout finds the cube and the goal. Plan with the result
by passing its directory to --model-path in scripts.evaluate or scripts.benchmark.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from world_model.dino_state import fit_readout


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the DINOv2 cube readout.")
    parser.add_argument("--features", type=Path, default=Path("results/panda_lift/models/dino_wm"),
                        help="Directory holding features.h5 from train_latent_world_model.")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--dynamics", type=Path, required=True, help="Learned state dynamics (.npz).")
    parser.add_argument("--pca-dim", type=int, default=256)
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge regularization.")
    parser.add_argument("--output", type=Path, default=Path("results/panda_lift/models/dino_state"))
    args = parser.parse_args()
    if not args.dynamics.exists():
        parser.error(f"--dynamics {args.dynamics} does not exist")

    import h5py

    states, goals = [], []
    for path in args.data:
        with h5py.File(path, "r") as f:
            for name in sorted(f):
                states.append(f[f"{name}/state"][()])
                goals.append(np.array(f[name].attrs["goal"]))
    with h5py.File(args.features / "features.h5", "r") as f:
        config = json.loads(f.attrs["config"])
        cameras = list(f.attrs["cameras"])
        names = sorted(f)
        if len(names) != len(states):
            parser.error(f"{len(names)} encoded episodes but {len(states)} in --data: pass the training files in order")
        episodes = [{
            "feat": {c: f[f"{n}/feat/{c}"][()].astype(np.float32) for c in cameras},
            "goal_feat": {c: f[f"{n}/goal_feat/{c}"][()][None] for c in cameras},
            "proprio": f[f"{n}/proprio"][()], "goal_proprio": f[f"{n}/goal_proprio"][()][None],
            "state": s, "goal": g,
        } for n, s, g in zip(names, states, goals)]
    val = episodes[::10]
    train = [ep for i, ep in enumerate(episodes) if i % 10]
    print(f"Fitting the readout on {len(train)} episodes, checking on {len(val)}", flush=True)
    readout = fit_readout(train, cameras=cameras, pca_dim=args.pca_dim, alpha=args.alpha,
                          size=config["size"], grid=config["grid"], pretrained=config["pretrained"])

    pred = np.concatenate([readout.predict(ep["feat"], ep["proprio"]) for ep in val])
    true = np.concatenate([np.concatenate([ep["state"][:, 3:6] - ep["state"][:, 0:3], ep["state"][:, 7:8]], 1) for ep in val])
    err = 100 * np.linalg.norm(pred[:, :3] - true[:, :3], axis=1)
    near = np.linalg.norm(true[:, :3], axis=1) < 0.10
    if near.sum() < 20:
        near = np.ones(len(true), dtype=bool)
    grasp = np.mean((pred[:, 3] > 0.5) == (true[:, 3] > 0.5))
    goal_err = [100 * np.linalg.norm(ep["goal_proprio"][0, :3] + readout.predict(ep["goal_feat"], ep["goal_proprio"])[0, :3] - ep["goal"])
                for ep in val]
    summary = {
        "cube_error_cm_median": float(np.median(err)), "cube_error_cm_near_median": float(np.median(err[near])),
        "cube_error_cm_near_p90": float(np.percentile(err[near], 90)), "grasp_accuracy": float(grasp),
        "goal_error_cm_median": float(np.median(goal_err)), "goal_error_cm_max": float(np.max(goal_err)),
    }
    print(f"Cube position error: median {summary['cube_error_cm_median']:.1f} cm overall, "
          f"{summary['cube_error_cm_near_median']:.1f} cm near the cube (90th pct {summary['cube_error_cm_near_p90']:.1f} cm)")
    print(f"Grasp read correctly {grasp:.0%}; goal from the goal image off by median {summary['goal_error_cm_median']:.1f} cm "
          f"(max {summary['goal_error_cm_max']:.1f} cm)")
    readout.metadata.update(summary, dynamics_path=str(args.dynamics), features=str(args.features),
                            data=[str(p) for p in args.data], pca_dim=args.pca_dim, alpha=args.alpha)
    readout.save(args.output)
    print(f"Saved the DINOv2 state planner to {args.output} (dynamics: {args.dynamics})")


if __name__ == "__main__":
    main()
