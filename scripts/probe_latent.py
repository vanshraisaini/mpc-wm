"""! Does z know where the cube is? Linear probes from latent features to the cube's position.

Run from the repository root with the same data files the model was trained on:
    python -m scripts.probe_latent --model results/panda_lift/models/dino_wm \
        --data results/panda_lift/data/lift_images.h5 results/panda_lift/data/lift_images_offset.h5
To grasp, the planner must know where the cube is relative to the fingers to about a
centimeter, and whether it is held. This fits ridge regression from several versions of
the latent features to those quantities on the training episodes and reports the error
on held-back episodes, near the cube (gripper within 10 cm) where it matters. Comparing
versions shows whether the cube is lost by the 4x4 pooling and 64-number PCA, by one
camera, or not at all. Simulator state is read only as the probe's target.

It then checks the predictor: from true z and the recorded actions, it rolls z forward
14 steps and reads the cube's height off the predicted z with the same probe. On windows
where the cube really rises (lifts) and where the gripper closes near the cube without
lifting it (misses), a predictor that understands grasping predicts the rise for lifts
and none for misses.
"""

import argparse
from pathlib import Path

import numpy as np

from world_model.latent import LatentSpace, fit_pca


def load(model: Path, data_files):
    import h5py

    space = LatentSpace.load(model / "latent.npz")
    states = []
    for path in data_files:
        with h5py.File(path, "r") as f:
            states += [f[f"{name}/state"][()] for name in sorted(f)]
    with h5py.File(model / "features.h5", "r") as f:
        names = sorted(f)
        if len(names) != len(states):
            raise SystemExit(f"{len(names)} encoded episodes but {len(states)} in --data: pass the training files in order")
        feats = [{c: f[f"{n}/feat/{c}"][()].astype(np.float32) for c in space.cameras} for n in names]
        proprio = [f[f"{n}/proprio"][()] for n in names]
        _actions[:] = [f[f"{n}/action"][()] for n in names]
    return space, feats, proprio, states


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe latent features for the cube position.")
    parser.add_argument("--model", type=Path, default=Path("results/panda_lift/models/dino_wm"))
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--stride", type=int, default=3, help="Use every n-th frame.")
    args = parser.parse_args()

    from sklearn.linear_model import Ridge

    space, feats, proprio, states = load(args.model, args.data)
    idx = np.arange(len(states))
    train, val = idx[idx % 10 != 0], idx[idx % 10 == 0]
    cams = space.cameras
    rng = np.random.default_rng(0)
    big_pca = {}
    for c in cams:
        frames = np.concatenate([feats[i][c][::args.stride] for i in train])
        sample = frames[rng.choice(len(frames), size=min(len(frames), 20000), replace=False)]
        big_pca[c] = fit_pca(sample, 256)

    def version(name, episodes):
        rows = []
        for i in episodes:
            f, s = feats[i], slice(None, None, args.stride)
            parts = []
            for c in cams:
                if name in ("z", "images only", f"only {c}"):
                    parts.append((f[c][s] - space.pca[c][0]) @ space.pca[c][1].T)
                if name == "256 PCA per camera":
                    parts.append((f[c][s] - big_pca[c][0]) @ big_pca[c][1].T)
            if name in ("z", "proprio only", "256 PCA per camera"):
                parts.append(proprio[i][s])
            rows.append(np.concatenate(parts, axis=1))
        return np.concatenate(rows)

    def targets(episodes):
        st = np.concatenate([states[i][::args.stride] for i in episodes])
        return 100 * (st[:, 3:6] - st[:, 0:3]), st[:, 7]

    rel_train, grasp_train = targets(train)
    rel_val, grasp_val = targets(val)
    near = np.linalg.norm(rel_val, axis=1) < 10
    print(f"{len(rel_train)} training frames, {len(rel_val)} held-back frames ({near.sum()} with the gripper within 10 cm of the cube)")
    if near.sum() < 20:
        print("Few held-back frames near the cube; reporting all frames instead")
        near = np.ones(len(rel_val), dtype=bool)
    print(f"Predicting the mean: cube-to-gripper error {np.median(np.linalg.norm(rel_val[near] - rel_train.mean(0), axis=1)):.1f} cm near the cube")
    names = ["proprio only", "z", "images only"] + [f"only {c}" for c in cams] + ["256 PCA per camera"]
    for name in names:
        x_train, x_val = version(name, train), version(name, val)
        mean, std = x_train.mean(0), x_train.std(0) + 1e-6
        x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
        rel = Ridge(alpha=1.0).fit(x_train, rel_train).predict(x_val)
        grasp = Ridge(alpha=1.0).fit(x_train, grasp_train).predict(x_val)
        err = np.linalg.norm(rel[near] - rel_val[near], axis=1)
        acc = np.mean((grasp[near] > 0.5) == (grasp_val[near] > 0.5))
        print(f"PROBE {name:<28} cube-to-gripper error near the cube: median {np.median(err):.1f} cm, "
              f"90th pct {np.percentile(err, 90):.1f} cm; grasp correct {acc:.0%}")
    predictor_check(args.model, space, feats, proprio, states, train, val)


def predictor_check(model_dir: Path, space, feats, proprio, states, train, val, horizon=14, stride=5):
    from sklearn.linear_model import Ridge

    from world_model.latent import LatentWorldModel

    model = LatentWorldModel.load(model_dir)
    z = [space.project(feats[i], proprio[i]) for i in range(len(states))]
    z_train = np.concatenate([z[i][::3] for i in train])
    cube_z_train = np.concatenate([states[i][::3, 5] for i in train])
    mean, std = z_train.mean(0), z_train.std(0) + 1e-6
    probe = Ridge(alpha=1.0).fit((z_train - mean) / std, cube_z_train)

    def height(zs):
        return probe.predict((zs.reshape(-1, zs.shape[-1]) - mean) / std).reshape(zs.shape[:-1])

    starts, ends, acts, kinds, true_rise = [], [], [], [], []
    for i in val:
        st = states[i]
        for t in range(0, len(st) - 1 - horizon, stride):
            rise = st[t + horizon, 5] - st[t, 5]
            near = np.linalg.norm(st[t:t + horizon, 3:6] - st[t:t + horizon, 0:3], axis=1).min() < 0.03
            closes = st[t + horizon, 6] < st[t, 6] - 0.01
            if rise > 0.03:
                kind = "lift"
            elif near and closes and rise < 0.005:
                kind = "miss"
            else:
                continue
            starts.append(z[i][t]); ends.append(z[i][t + horizon]); kinds.append(kind); true_rise.append(rise)
            acts.append(np.asarray(_actions[i][t:t + horizon], np.float32))
    if not starts:
        print("No lift or miss windows in the held-back episodes")
        return
    starts, ends, acts = np.asarray(starts), np.asarray(ends), np.asarray(acts)
    kinds, true_rise = np.asarray(kinds), np.asarray(true_rise)
    read = height(ends) - height(starts)
    end = None
    for z_k, _ in model.rollout_batch(starts, acts):
        end = z_k.mean(axis=0)
    predicted = height(end) - height(starts)
    for kind, label in (("lift", "lifts"), ("miss", "misses")):
        sel = kinds == kind
        if sel.any():
            print(f"PREDICTOR {label} ({sel.sum()} windows): true cube rise median {100 * np.median(true_rise[sel]):.1f} cm, "
                  f"predicted rise median {100 * np.median(predicted[sel]):.1f} cm "
                  f"(read from the true end z: {100 * np.median(read[sel]):.1f} cm)")


_actions: list = []


if __name__ == "__main__":
    main()
