"""! Train the DINOv2 latent world model (proposal section 3, DINO-WM style) from image data.

Run from the repository root, after collecting image episodes with goal images:
    python -m scripts.collect_data --episodes 100 --policies random scripted noisy_scripted offset_grasp \
        --noise 0.6 --output results/panda_lift/data/lift_images.h5
    python -m scripts.train_latent_world_model --data results/panda_lift/data/lift_images.h5
Images are encoded once with frozen DINOv2 and cached next to the model, so retraining
with other settings skips that step. Every 10th episode is held back for validation.
Plan with the result by passing its directory to --model-path in scripts.evaluate or
scripts.benchmark.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from world_model.latent import (
    LatentSpace,
    LatentWorldModel,
    fit_latent_dynamics,
    fit_pca,
    get_encoder,
)
from world_model.state_model import StateDynamicsEnsemble, StateDynamicsMLP


def encode_files(paths, cache: Path, size: int, grid: int, pretrained: bool, device: str) -> Path:
    """! Write DINOv2 grid features for every frame and goal image of every episode to cache."""
    import h5py

    config = dict(files=[str(p) for p in paths], size=size, grid=grid, pretrained=pretrained)
    if cache.exists():
        with h5py.File(cache, "r") as f:
            if json.loads(f.attrs.get("config", "{}")) == config:
                print(f"Reusing DINOv2 features in {cache}", flush=True)
                return cache
    encoder = get_encoder(size, grid, pretrained, device)
    print(f"Encoding images with DINOv2 on {encoder.device} ({size}px, {grid}x{grid} grid)", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with h5py.File(cache, "w") as out:
        out.attrs["config"] = json.dumps(config)
        for path in paths:
            with h5py.File(path, "r") as src:
                cameras = list(src.attrs["cameras"])
                out.attrs["cameras"] = cameras
                for name in sorted(src):
                    group = src[name]
                    if "images" not in group or "goal_images" not in group:
                        raise ValueError(f"{path}:{name} has no images or goal images; collect without "
                                         "--state-only or --no-goal-images")
                    dst = out.create_group(f"ep_{count:05d}")
                    dst.attrs["policy"] = group.attrs["policy"]
                    for camera in cameras:
                        dst.create_dataset(f"feat/{camera}", data=encoder.encode(group[f"images/{camera}"][()]).astype(np.float16))
                        dst.create_dataset(f"goal_feat/{camera}", data=encoder.encode(group[f"goal_images/{camera}"][()][None])[0])
                    for key in ("proprio", "action", "cost", "goal_proprio"):
                        dst.create_dataset(key, data=group[key][()])
                    count += 1
                    if count % 20 == 0:
                        print(f"  encoded {count} episodes", flush=True)
    print(f"Encoded {count} episodes to {cache}", flush=True)
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the DINOv2 latent world model.")
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="Image HDF5 file(s) with goal images.")
    parser.add_argument("--output", type=Path, default=Path("results/panda_lift/models/dino_wm"))
    parser.add_argument("--dino-size", type=int, default=224, help="DINOv2 input size (multiple of 14).")
    parser.add_argument("--grid", type=int, default=4, help="Patch features are pooled to grid x grid.")
    parser.add_argument("--latent-dim", type=int, default=64, help="PCA dimensions per camera.")
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 128], help="Predictor layers; bigger is slower to plan.")
    parser.add_argument("--train-horizon", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Several seeds make an ensemble.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps (for DINOv2 and training).")
    parser.add_argument("--no-pretrained", action="store_true", help="Untrained DINOv2 (tests only).")
    args = parser.parse_args()

    import h5py

    cache = encode_files(args.data, args.output / "features.h5", args.dino_size, args.grid,
                         not args.no_pretrained, args.device)
    with h5py.File(cache, "r") as f:
        cameras = list(f.attrs["cameras"])
        names = sorted(f)
        episodes = [{
            "feat": {c: f[f"{n}/feat/{c}"][()].astype(np.float32) for c in cameras},
            "goal_feat": {c: f[f"{n}/goal_feat/{c}"][()][None] for c in cameras},
            "proprio": f[f"{n}/proprio"][()], "goal_proprio": f[f"{n}/goal_proprio"][()][None],
            "action": f[f"{n}/action"][()], "cost": f[f"{n}/cost"][()],
        } for n in names]
    val = episodes[::10]
    train = [ep for i, ep in enumerate(episodes) if i % 10]
    print(f"Training on {len(train)} episodes, validating on {len(val)}", flush=True)

    rng = np.random.default_rng(0)
    pca = {}
    for camera in cameras:
        frames = np.concatenate([ep["feat"][camera] for ep in train])
        sample = frames[rng.choice(len(frames), size=min(len(frames), 30000), replace=False)]
        pca[camera] = fit_pca(sample, args.latent_dim)
        kept = np.sum(np.var((sample - pca[camera][0]) @ pca[camera][1].T, axis=0)) / np.sum(np.var(sample, axis=0))
        print(f"PCA {camera}: {args.latent_dim} dims keep {kept:.0%} of feature variance", flush=True)

    space = LatentSpace(cameras, pca, size=args.dino_size, grid=args.grid,
                        pretrained=not args.no_pretrained, z_scale=np.ones(1), kappa=1.0)
    for ep in episodes:
        ep["z"] = space.project(ep["feat"], ep["proprio"])
        ep["z_goal"] = space.project(ep["goal_feat"], ep["goal_proprio"])[0]
    z_train = np.concatenate([ep["z"] for ep in train])
    space.z_scale = np.maximum(z_train.std(0), 1e-6).astype(np.float32)
    space.z_low, space.z_high = z_train.min(0), z_train.max(0)
    dist = np.concatenate([space.distance(ep["z"], ep["z_goal"]) for ep in train])
    costs = np.concatenate([ep["cost"] for ep in train])
    space.cost_range = (float(costs.min()), float(costs.max()))
    space.kappa = float(costs.std() / max(dist.std(), 1e-9))
    val_dist = np.concatenate([space.distance(ep["z"], ep["z_goal"]) for ep in val])
    val_cost = np.concatenate([ep["cost"] for ep in val])
    corr = float(np.corrcoef(val_dist, val_cost)[0, 1])
    print(f"Latent goal distance vs true cost (1) on validation: correlation {corr:.2f}", flush=True)

    members = []
    for seed in args.seeds:
        print(f"Training latent dynamics, seed {seed}", flush=True)
        members.append(fit_latent_dynamics(
            [(ep["z"], ep["action"]) for ep in train], [(ep["z"], ep["action"]) for ep in val],
            hidden=args.hidden, horizon=args.train_horizon, seed=seed, epochs=args.epochs,
            device=args.device,
        ))
    cost_head = StateDynamicsMLP.fit(z_train, costs[:, None], hidden=(128, 128), seed=0)
    z_val = np.concatenate([ep["z"] for ep in val])
    pred = cost_head.predict(z_val)[:, 0]
    r2 = 1.0 - np.mean((pred - val_cost) ** 2) / np.var(val_cost)
    print(f"Cost head on validation: R^2 {r2:.3f}", flush=True)

    model = LatentWorldModel(space, StateDynamicsEnsemble(members), cost_head)
    model.save(args.output)
    summary = {
        "data": [str(p) for p in args.data], "cameras": cameras, "dino_size": args.dino_size,
        "grid": args.grid, "latent_dim": args.latent_dim, "z_dim": int(z_train.shape[1]),
        "kappa": space.kappa, "val_goal_distance_cost_corr": corr, "val_cost_head_r2": float(r2),
        "dynamics": [m.metadata for m in members], "pretrained": not args.no_pretrained,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved latent world model ({summary['z_dim']}-D z, {len(members)} dynamics model(s)) to {args.output}")


if __name__ == "__main__":
    main()
