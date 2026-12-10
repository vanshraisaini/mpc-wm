"""! Fit the readout from the latent z to the cube position, for the state_cost diagnostic.

Run from the repository root with the data the latent model was trained on, in order:
    python -m scripts.train_z_readout --model results/panda_lift/models/dino_wm \
        --data results/panda_lift/data/lift_images.h5 results/panda_lift/data/lift_images_offset.h5
It writes z_readout.npz into the model directory. Planning with
--model-kwarg state_cost=1 then keeps the latent predictor but scores predicted z with
cost (1) through this readout, instead of cost (3).
"""

import argparse
from pathlib import Path

import numpy as np

from world_model.latent import LatentSpace, ZReadout


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the z to cube-position readout.")
    parser.add_argument("--model", type=Path, default=Path("results/panda_lift/models/dino_wm"))
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    import h5py

    space = LatentSpace.load(args.model / "latent.npz")
    states = []
    for path in args.data:
        with h5py.File(path, "r") as f:
            states += [f[f"{name}/state"][()] for name in sorted(f)]
    with h5py.File(args.model / "features.h5", "r") as f:
        names = sorted(f)
        if len(names) != len(states):
            parser.error(f"{len(names)} encoded episodes but {len(states)} in --data: pass the training files in order")
        z = [space.project({c: f[f"{n}/feat/{c}"][()].astype(np.float32) for c in space.cameras},
                           f[f"{n}/proprio"][()]) for n in names]
    offsets = [s[:, 3:6] - s[:, 0:3] for s in states]
    train = [i for i in range(len(z)) if i % 10]
    val = list(range(0, len(z), 10))
    readout = ZReadout.fit(np.concatenate([z[i] for i in train]), np.concatenate([offsets[i] for i in train]))
    pred = readout.predict(np.concatenate([z[i] for i in val]))
    true = np.concatenate([offsets[i] for i in val])
    err = 100 * np.linalg.norm(pred - true, axis=1)
    near = np.linalg.norm(true, axis=1) < 0.10
    if near.sum() < 20:
        near = np.ones(len(true), dtype=bool)
    readout.metadata.update(val_error_cm_near_median=float(np.median(err[near])), data=[str(p) for p in args.data])
    readout.save(args.model / "z_readout.npz")
    print(f"z readout: cube position error near the cube median {np.median(err[near]):.1f} cm "
          f"(90th pct {np.percentile(err[near], 90):.1f} cm); saved to {args.model / 'z_readout.npz'}")


if __name__ == "__main__":
    main()
