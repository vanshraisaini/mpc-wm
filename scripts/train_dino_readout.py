"""! Train the DINOv2 object readout for the DINOv2 state planner (world_model.dino_state).

Run from the repository root with a learned state dynamics model from train_state_dynamics.
The images are encoded with frozen DINOv2 once and cached in --features/features.h5:
    python -m scripts.train_dino_readout --features results/panda_lift/models/dino_wm \
        --data results/panda_lift/data/lift_images.h5 results/panda_lift/data/lift_images_offset.h5 \
        --dynamics results/panda_lift/models/ms.npz --output results/panda_lift/models/dino_state
PickPlaceCan works the same way (its readout uses --head mlp):
    python -m scripts.train_dino_readout --features results/pick_place_can/models/dino_features \
        --data results/pick_place_can/data/can_images.h5 \
        --dynamics results/pick_place_can/models/ms.npz --output results/pick_place_can/models/dino_state
With several --dynamics (one per training seed), pass as many --output directories: the
readout is fit once and saved with each predictor. The environment is read from the data files. Pass --data in the same order as when the
features were encoded. Every 10th episode is
held back to report how well the readout finds the cube and the goal. Plan with the result
by passing its directory to --model-path in scripts.evaluate or scripts.benchmark.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from world_model.dino_state import fit_readout_projected
from world_model.dino_features import fit_pca

# Frames sampled across training episodes for each camera's PCA, as in fit_readout.
MAX_PCA_FRAMES = 30000


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the DINOv2 cube readout.")
    parser.add_argument("--features", type=Path, default=Path("results/panda_lift/models/dino_wm"),
                        help="Directory for the cached DINOv2 features (features.h5).")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--dynamics", type=Path, nargs="+", required=True,
                        help="Learned state dynamics (.npz), one per --output.")
    parser.add_argument("--pca-dim", type=int, default=256)
    parser.add_argument("--alpha", type=float, default=1.0, help="Ridge regularization.")
    parser.add_argument("--head", choices=("linear", "mlp"), default="linear",
                        help="linear (ridge) readout, or a small neural network (mlp) on the same features.")
    parser.add_argument("--dino-size", type=int, default=224, help="DINOv2 input size, when encoding.")
    parser.add_argument("--grid", type=int, default=4, help="Patch pooling grid, when encoding.")
    parser.add_argument("--device", default="auto", help="DINOv2 device when encoding: auto, cpu, cuda, mps.")
    parser.add_argument("--output", type=Path, nargs="+", default=[Path("results/panda_lift/models/dino_state")])
    args = parser.parse_args()
    if len(args.dynamics) != len(args.output):
        parser.error("pass one --output directory per --dynamics model")
    for path in args.dynamics:
        if not path.exists():
            parser.error(f"--dynamics {path} does not exist")

    import h5py

    from world_model.dino_features import encode_files
    from scripts.train_state_dynamics import data_env

    env_name = data_env(args.data)
    cache = args.features / "features.h5"
    if cache.exists():
        with h5py.File(cache, "r") as f:
            encoded = json.loads(f.attrs.get("config", "{}")).get("files")
        if encoded != [str(p) for p in args.data]:
            parser.error(f"{cache} holds features of {encoded}, not --data {[str(p) for p in args.data]}")
    else:
        encode_files(args.data, cache, args.dino_size, args.grid, True, args.device)

    states, goals = [], []
    for path in args.data:
        with h5py.File(path, "r") as f:
            for name in sorted(f):
                states.append(f[f"{name}/state"][()])
                goals.append(np.array(f[name].attrs["goal"]))
    with h5py.File(cache, "r") as f:
        config = json.loads(f.attrs["config"])
        cameras = list(f.attrs["cameras"])
        names = sorted(f)
        if len(names) != len(states):
            parser.error(f"{len(names)} encoded episodes but {len(states)} in --data: pass the training files in order")
        train_names = [n for i, n in enumerate(names) if i % 10]
        # PCA on a sample of training frames, read episode by episode.
        rng = np.random.default_rng(0)
        per_episode = max(1, MAX_PCA_FRAMES // len(train_names))
        pca = {}
        for c in cameras:
            sample = []
            for n in train_names:
                data = f[f"{n}/feat/{c}"]
                idx = np.sort(rng.choice(data.shape[0], size=min(per_episode, data.shape[0]), replace=False))
                sample.append(data[idx].astype(np.float32))
            pca[c] = fit_pca(np.concatenate(sample), args.pca_dim)

        def project(array, c):
            return (np.asarray(array, np.float32) - pca[c][0]) @ pca[c][1].T

        episodes = [{
            "proj": {c: project(f[f"{n}/feat/{c}"][()], c) for c in cameras},
            "goal_proj": {c: project(f[f"{n}/goal_feat/{c}"][()][None], c) for c in cameras},
            "proprio": f[f"{n}/proprio"][()], "goal_proprio": f[f"{n}/goal_proprio"][()][None],
            "state": s, "goal": g,
        } for n, s, g in zip(names, states, goals)]
    val = episodes[::10]
    train = [ep for i, ep in enumerate(episodes) if i % 10]
    print(f"Fitting the readout on {len(train)} episodes, checking on {len(val)}", flush=True)
    readout = fit_readout_projected(train, pca, cameras=cameras, alpha=args.alpha,
                                    size=config["size"], grid=config["grid"], pretrained=config["pretrained"],
                                    head=args.head, device="cpu")

    pred = np.concatenate([readout.predict_projected(ep["proj"], ep["proprio"]) for ep in val])
    true = np.concatenate([np.concatenate([ep["state"][:, 3:6] - ep["state"][:, 0:3], ep["state"][:, 7:8]], 1) for ep in val])
    err = 100 * np.linalg.norm(pred[:, :3] - true[:, :3], axis=1)
    near = np.linalg.norm(true[:, :3], axis=1) < 0.10
    if near.sum() < 20:
        near = np.ones(len(true), dtype=bool)
    grasp = np.mean((pred[:, 3] > 0.5) == (true[:, 3] > 0.5))
    goal_err = [100 * np.linalg.norm(ep["goal_proprio"][0, :3] + readout.predict_projected(ep["goal_proj"], ep["goal_proprio"])[0, :3] - ep["goal"])
                for ep in val]
    summary = {
        "cube_error_cm_median": float(np.median(err)), "cube_error_cm_near_median": float(np.median(err[near])),
        "cube_error_cm_near_p90": float(np.percentile(err[near], 90)), "grasp_accuracy": float(grasp),
        "goal_error_cm_median": float(np.median(goal_err)), "goal_error_cm_max": float(np.max(goal_err)),
    }
    print(f"Object position error: median {summary['cube_error_cm_median']:.1f} cm overall, "
          f"{summary['cube_error_cm_near_median']:.1f} cm near the cube (90th pct {summary['cube_error_cm_near_p90']:.1f} cm)")
    print(f"Grasp read correctly {grasp:.0%}; goal from the goal image off by median {summary['goal_error_cm_median']:.1f} cm "
          f"(max {summary['goal_error_cm_max']:.1f} cm)")
    readout.metadata.update(summary, env=env_name, features=str(args.features),
                            data=[str(p) for p in args.data], pca_dim=args.pca_dim, alpha=args.alpha)
    for dynamics, output in zip(args.dynamics, args.output):
        readout.metadata["dynamics_path"] = str(dynamics)
        readout.save(output)
        print(f"Saved the DINOv2 state planner to {output} (dynamics: {dynamics})")


if __name__ == "__main__":
    main()
