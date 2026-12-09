"""! Check a trained latent world model offline, on its held-back episodes, before planning with it.

Run from the repository root:
    python -m scripts.diagnose_latent_model --model results/panda_lift/models/dino_wm
From true start states and the recorded actions, the predictor rolls z forward 1, 5 and
14 steps (the MPPI horizon). The script reports how far the predicted end-effector
position (part of z's proprioception) and the whole of z drift from the truth, next to
the error of predicting no change at all. A predictor that has learned how actions move
the arm beats "no change" clearly; one that has not will mislead MPPI. It also reports
the cost head's error on predicted z.
"""

import argparse
from pathlib import Path

import numpy as np

from world_model.latent import LatentWorldModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline check of a latent world model.")
    parser.add_argument("--model", type=Path, default=Path("results/panda_lift/models/dino_wm"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 14])
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()

    import h5py

    model = LatentWorldModel.load(args.model)
    space = model.space
    ee = slice(sum(space.pca[c][1].shape[0] for c in space.cameras), None)
    with h5py.File(args.model / "features.h5", "r") as f:
        names = sorted(f)[::10]
        episodes = [(
            space.project({c: f[f"{n}/feat/{c}"][()].astype(np.float32) for c in space.cameras},
                          f[f"{n}/proprio"][()]),
            f[f"{n}/action"][()].astype(np.float32),
            f[f"{n}/cost"][()],
        ) for n in names]
    print(f"{len(episodes)} held-back episodes, {len(model.dynamics)} dynamics model(s), z is {episodes[0][0].shape[1]}-D")

    for h in args.horizons:
        starts, acts, ends, end_costs = [], [], [], []
        for z, u, cost in episodes:
            for t in range(0, len(u) - h + 1, args.stride):
                starts.append(z[t]); acts.append(u[t:t + h]); ends.append(z[t + h]); end_costs.append(cost[t + h])
        starts, acts, ends = np.asarray(starts), np.asarray(acts), np.asarray(ends)
        pred = None
        for z_k, _ in model.rollout_batch(starts, acts):
            pred = z_k.mean(axis=0)
        ee_err = 100 * np.linalg.norm(pred[:, ee][:, :3] - ends[:, ee][:, :3], axis=1)
        ee_still = 100 * np.linalg.norm(starts[:, ee][:, :3] - ends[:, ee][:, :3], axis=1)
        z_err = space.distance(pred, ends)
        z_still = space.distance(starts, ends)
        cost_err = np.abs(model.predict_cost(pred) - np.asarray(end_costs))
        print(
            f"{h:2d} steps ({len(starts)} windows): gripper position error {np.median(ee_err):.1f} cm "
            f"(no-change {np.median(ee_still):.1f} cm), z error {np.median(z_err):.3f} "
            f"(no-change {np.median(z_still):.3f}), cost head error {np.median(cost_err):.4f} "
            f"(true cost median {np.median(end_costs):.4f})"
        )


if __name__ == "__main__":
    main()
