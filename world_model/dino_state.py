"""! DINOv2 sees the object, the learned state model plans: pixel-based MPC through a read-out latent.

Probes showed that frozen DINOv2 features hold the cube's position relative to the
gripper to within about 0.7 cm and whether it is grasped 98% of the time, while
predicting the full latent forward and scoring it was the weak link for planning. This
planner keeps the DINOv2 latent but reads it out into the two quantities a camera has
to supply:

- cube position (relative to the gripper) and grasp, read from DINOv2 features of both
  cameras plus proprioception by a linear readout trained with simulator labels (the
  same kind of supervision as the cost head; simulator state is never used at test time);
- the gripper's position, opening and velocity come from proprioception, as before.

The estimated state goes into the learned state dynamics of ablation (a) (multi-step
trained model or ensemble), planned with the baseline's MPPI and cost (1). The goal is
read from the goal image the same way: the cube position estimated in the goal image.

PickPlaceCan works the same way with the can in place of the cube: the readout gives the
can's position relative to the gripper and the grasp, and the learned state model is
scored with the PickPlaceCan baseline's task cost (world_model.state_model.LearnedCanModel).
"""

import dataclasses

import json
from pathlib import Path

import numpy as np

from mpc_baseline.models.base import MPCSetup
from world_model.dino_features import fit_pca, get_encoder, render_goal_isolated


class CubeReadout:
    """! Linear readout from DINOv2 grid features (PCA per camera) and proprio to cube offset and grasp."""

    def __init__(self, cameras, pca, x_mean, x_std, coef, intercept, *, size, grid, pretrained, metadata=None,
                 mlp=None):
        """! mlp, when given, is a list of (weight (out, in), bias) layers with ReLU between them,
        used in place of the linear coef and intercept (a nonlinear readout)."""
        self.cameras = tuple(cameras)
        self.pca = {c: (np.asarray(m, np.float32), np.asarray(v, np.float32)) for c, (m, v) in pca.items()}
        self.x_mean, self.x_std = np.asarray(x_mean, np.float32), np.asarray(x_std, np.float32)
        self.coef, self.intercept = np.asarray(coef, np.float32), np.asarray(intercept, np.float32)
        self.mlp = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in mlp] if mlp else None
        self.size, self.grid, self.pretrained = size, grid, pretrained
        self.metadata = dict(metadata or {})

    def _head(self, x: np.ndarray) -> np.ndarray:
        if self.mlp is None:
            return x @ self.coef.T + self.intercept
        for i, (w, b) in enumerate(self.mlp):
            x = x @ w.T + b
            if i < len(self.mlp) - 1:
                x = np.maximum(x, 0.0)
        return x

    def project(self, feats: dict) -> dict:
        """! Each camera's DINOv2 features projected onto its PCA directions."""
        return {c: (np.asarray(feats[c], np.float32) - self.pca[c][0]) @ self.pca[c][1].T for c in self.cameras}

    def inputs(self, feats: dict, proprio: np.ndarray) -> np.ndarray:
        return self._standardize(self.project(feats), proprio)

    def _standardize(self, projected: dict, proprio: np.ndarray) -> np.ndarray:
        parts = [projected[c] for c in self.cameras] + [np.asarray(proprio, np.float32)]
        return (np.concatenate(parts, axis=-1) - self.x_mean) / self.x_std

    def predict(self, feats: dict, proprio: np.ndarray) -> np.ndarray:
        """! (N, 4): cube position minus gripper position (m), then grasp score (about 0 or 1)."""
        return self._head(self.inputs(feats, proprio))

    def predict_projected(self, projected: dict, proprio: np.ndarray) -> np.ndarray:
        """! predict, from features already projected with project."""
        return self._head(self._standardize(projected, proprio))

    def estimate(self, images: dict, proprio: np.ndarray, encoder) -> tuple[np.ndarray, float]:
        """! (cube position minus gripper position (m), grasp score) for one observation."""
        feats = {c: encoder.encode(images[c][None]) for c in self.cameras}
        out = self.predict(feats, np.asarray(proprio)[None])[0]
        return out[:3].astype(np.float64), float(out[3])

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = dict(x_mean=self.x_mean, x_std=self.x_std, coef=self.coef, intercept=self.intercept)
        for c, (m, v) in self.pca.items():
            arrays[f"pca_mean_{c}"], arrays[f"pca_components_{c}"] = m, v
        for i, (w, b) in enumerate(self.mlp or []):
            arrays[f"mlp_w{i}"], arrays[f"mlp_b{i}"] = w, b
        meta = dict(self.metadata, cameras=list(self.cameras), size=self.size, grid=self.grid,
                    pretrained=self.pretrained, mlp_layers=len(self.mlp or []))
        np.savez(directory / "readout.npz", **arrays, meta=json.dumps(meta))

    @classmethod
    def load(cls, directory: Path) -> "CubeReadout":
        with np.load(Path(directory) / "readout.npz") as data:
            meta = json.loads(str(data["meta"]))
            pca = {c: (data[f"pca_mean_{c}"], data[f"pca_components_{c}"]) for c in meta["cameras"]}
            mlp = [(data[f"mlp_w{i}"], data[f"mlp_b{i}"]) for i in range(meta.get("mlp_layers", 0))]
            return cls(meta["cameras"], pca, data["x_mean"], data["x_std"], data["coef"], data["intercept"],
                       size=meta["size"], grid=meta["grid"], pretrained=meta["pretrained"], metadata=meta,
                       mlp=mlp or None)


def fit_readout(train, *, cameras, pca_dim: int = 256, alpha: float = 1.0, size: int, grid: int,
                pretrained: bool, max_pca_frames: int = 30000) -> CubeReadout:
    """! Fit PCA and ridge regression; train holds dicts with feat, proprio and state per episode."""
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(0)
    pca = {}
    for c in cameras:
        frames = np.concatenate([ep["feat"][c] for ep in train])
        sample = frames[rng.choice(len(frames), size=min(len(frames), max_pca_frames), replace=False)]
        pca[c] = fit_pca(sample, pca_dim)
    projected = [
        {"proj": {c: (ep["feat"][c] - pca[c][0]) @ pca[c][1].T for c in cameras},
         "proprio": ep["proprio"], "state": ep["state"]}
        for ep in train
    ]
    return fit_readout_projected(projected, pca, cameras=cameras, alpha=alpha, size=size, grid=grid,
                                 pretrained=pretrained)


def fit_mlp_head(x: np.ndarray, targets: np.ndarray, *, hidden=(512, 512), epochs: int = 40, seed: int = 0,
                 device: str = "cpu") -> list:
    """! Fit a small ReLU network from standardized inputs to (offset (m), grasp); return its layers.

    Offsets are learned in centimeters so both outputs have similar scale; the last layer is
    rescaled afterwards so the network outputs meters. The epoch with the lowest error on a
    held-back tenth of the rows is kept.
    """
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = targets.astype(np.float32).copy()
    y[:, :3] *= 100.0
    order = rng.permutation(len(x))
    n_val = max(1, len(x) // 10)
    val, tr = order[:n_val], order[n_val:]
    xt, yt = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y)
    sizes = [x.shape[1], *hidden, y.shape[1]]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    net = torch.nn.Sequential(*layers).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = np.inf, None
    for epoch in range(epochs):
        net.train()
        for i in range(0, len(tr), 2048):
            idx = torch.from_numpy(tr[i:i + 2048])
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            loss = torch.nn.functional.mse_loss(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        rng.shuffle(tr)
        net.eval()
        with torch.no_grad():
            v = torch.nn.functional.mse_loss(net(xt[val].to(device)), yt[val].to(device)).item()
        if v < best:
            best, best_state = v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(f"  readout network epoch {epoch + 1}/{epochs}  held-back loss {v:.3f}", flush=True)
    net.load_state_dict(best_state)
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    out = [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()) for m in linear]
    w, b = out[-1]
    w, b = w.copy(), b.copy()
    w[:3] /= 100.0
    b[:3] /= 100.0
    out[-1] = (w, b)
    return out


def fit_readout_projected(train, pca: dict, *, cameras, alpha: float = 1.0, size: int, grid: int,
                          pretrained: bool, head: str = "linear", device: str = "cpu") -> CubeReadout:
    """! Ridge regression on features already projected with pca; train holds proj, proprio, state.

    Projecting each episode as it is read keeps only pca_dim numbers per camera and frame in
    memory, instead of every DINOv2 feature (gigabytes for 400-step PickPlaceCan episodes).
    """
    from sklearn.linear_model import Ridge

    raw = np.concatenate([
        np.concatenate([np.asarray(ep["proj"][c], np.float32) for c in cameras] + [ep["proprio"]], axis=1)
        for ep in train
    ])
    targets = np.concatenate([
        np.concatenate([ep["state"][:, 3:6] - ep["state"][:, 0:3], ep["state"][:, 7:8]], axis=1) for ep in train
    ])
    x_mean, x_std = raw.mean(0), raw.std(0) + 1e-6
    x = (raw - x_mean) / x_std
    ridge = Ridge(alpha=alpha).fit(x, targets)
    mlp = fit_mlp_head(x, targets, device=device) if head == "mlp" else None
    return CubeReadout(cameras, pca, x_mean, x_std, ridge.coef_, ridge.intercept_,
                       size=size, grid=grid, pretrained=pretrained, mlp=mlp,
                       metadata={"readout_head": head})


_READOUTS: dict[str, CubeReadout] = {}


def load_readout(directory) -> CubeReadout:
    key = str(Path(directory).resolve())
    if key not in _READOUTS:
        _READOUTS[key] = CubeReadout.load(Path(directory))
    return _READOUTS[key]


def is_dino_state_model(path) -> bool:
    return Path(path).is_dir() and (Path(path) / "readout.npz").exists()


class DinoStateModel:
    """! Estimate the object from the cameras, then score sequences with the learned state model.

    Only images and proprioception are read from the state: the object position and grasp
    flag in it are replaced by the readout's estimates before planning. inner_kwargs go
    to the env's learned planner (world_model.state_model.learned_setup).
    """

    # A new estimate farther than this (m) from the smoothed one restarts the smoothing, since
    # the object really moved (pushed or dropped).
    SMOOTH_RESET_M = 0.04

    def __init__(self, goal: np.ndarray, *, model_path, dynamics_path, env_name: str = "panda_lift",
                 goal_from_image: float = 1.0, uncertainty_weight: float = 10.0, smooth: float = 0.0,
                 **inner_kwargs):
        """! smooth in [0, 1): while the object is free, its estimated position is a running
        average that keeps this fraction of the previous estimate each step (0 turns it off).
        A free object does not move, so averaging removes frame-to-frame readout jitter."""
        from world_model.state_model import learned_setup

        self._smooth = float(smooth)
        self._obj_estimate = None

        self._readout = load_readout(model_path)
        self._encoder = get_encoder(self._readout.size, self._readout.grid, self._readout.pretrained)
        goal = np.asarray(goal, dtype=float)
        if goal_from_image:
            images, proprio = render_goal_isolated(goal, self._readout.cameras, env_name)
            offset, _ = self._readout.estimate(images, proprio, self._encoder)
            goal = proprio[:3].astype(float) + offset
        self.goal = goal
        inner = learned_setup(env_name, dynamics_path, uncertainty_weight)
        self._inner = inner.make_model(goal, **{**inner.model_kwargs, **inner_kwargs})

    def estimated_state(self, state):
        offset, grasp = self._readout.estimate(state.images, state.proprio, self._encoder)
        field = "cube_pos" if hasattr(state, "cube_pos") else "can_pos"
        grasped = bool(grasp > 0.5)
        obj = state.ee_pos + offset
        if self._smooth > 0.0:
            previous = self._obj_estimate
            if (not grasped and previous is not None
                    and np.linalg.norm(obj - previous) < self.SMOOTH_RESET_M):
                obj = self._smooth * previous + (1.0 - self._smooth) * obj
            self._obj_estimate = None if grasped else obj
        return dataclasses.replace(
            state, **{field: obj}, grasped=grasped, images=None, proprio=None,
        )

    def score_sequences(self, state, actions: np.ndarray) -> np.ndarray:
        return self._inner.score_sequences(self.estimated_state(state), actions)


# Earlier name, from when the planner existed only for Panda Lift.
DinoStateLiftModel = DinoStateModel


def dino_state_setup(env_name: str, model_path, uncertainty_weight: float | None = None) -> MPCSetup:
    """! The baseline's MPPI settings with the DINOv2 object readout and learned state dynamics."""
    from world_model.state_model import DEFAULT_UNCERTAINTY_WEIGHT, learned_setup

    readout = CubeReadout.load(Path(model_path))
    trained_on = readout.metadata.get("env", "panda_lift")
    if trained_on != env_name:
        raise ValueError(f"{model_path} was trained on {trained_on}, not {env_name}")
    weight = DEFAULT_UNCERTAINTY_WEIGHT if uncertainty_weight is None else uncertainty_weight
    inner = learned_setup(env_name, readout.metadata["dynamics_path"], weight)
    return MPCSetup(
        make_model=DinoStateModel,
        model_kwargs={
            "model_path": str(model_path), "dynamics_path": readout.metadata["dynamics_path"],
            "env_name": env_name, "goal_from_image": 1.0, "uncertainty_weight": weight,
        },
        mppi=inner.mppi,
        env_kwargs={"image_cameras": readout.cameras},
    )
