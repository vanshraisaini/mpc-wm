"""! Latent world model on frozen DINOv2 features, planned with the same MPPI (proposal section 3).

Follows DINO-WM (Zhou et al., arXiv 2411.04983) where real-time MPPI allows:

- Encoder: frozen DINOv2 ViT-S/14, patch tokens (not the CLS token), as in DINO-WM. The
  patch grid is average-pooled to grid x grid cells, which keeps where things are, and
  PCA (fit on training frames) compresses each camera to latent_dim numbers. z joins the
  cameras' codes and proprioception.
- Predictor: an MLP from (z, action) to the change in z, trained with the multi-step
  loss on its own rollouts. DINO-WM's 19M-parameter transformer over all 196 patches
  plans in about 53 s per call on an A6000; MPPI here scores 1024 sequences every 50 ms.
- No decoder in training. DINO-WM found that a reconstruction loss on the predictor
  hurt (0.92 to 0.80 on Push-T); the proposal's decoder was for visualization.
- Cost head: an MLP from z to cost (1), trained on simulator labels (the only use of
  ground-truth state, proposal section 3).
- Planning cost, proposal equation (3): goal_weight * kappa * distance from predicted z
  to z_goal + cost_weight * predicted cost + beta * |u|^2, summed over the horizon.
  z_goal encodes the goal image, rendered by placing the cube under the goal and lifting
  it. kappa scales the latent distance to cost (1)'s range on training data, so the
  baseline's MPPI temperature still fits.
- Guards against MPPI exploiting the model: predicted z is kept within the range seen
  in training (plus a margin) and the cost head's output within the range of real
  costs. Without them, planning drove the arm 75-87 cm away into states the model had
  never seen, where it predicted near-zero cost.

Training and planning need PyTorch and timm; pretrained weights download on first use.
"""

import json
from pathlib import Path

import numpy as np

from mpc_baseline.models.base import MPCSetup
from world_model.state_model import StateDynamicsEnsemble, StateDynamicsMLP

DINO_MODEL = "vit_small_patch14_dinov2.lvd142m"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DinoEncoder:
    """! Frozen DINOv2: uint8 images (N, H, W, 3) to grid-pooled patch features (N, grid*grid*384)."""

    def __init__(self, *, size: int = 224, grid: int = 4, device: str = "auto", pretrained: bool = True):
        import timm
        import torch

        if size % 14 or (size // 14) % grid:
            raise ValueError(f"size must be a multiple of 14 whose patch grid ({size // 14}) divides by {grid}")
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.size, self.grid, self.device, self.pretrained = size, grid, device, pretrained
        self._torch = torch
        self._model = timm.create_model(
            DINO_MODEL, pretrained=pretrained, num_classes=0, dynamic_img_size=True
        ).eval().to(device)
        self._prefix = self._model.num_prefix_tokens
        self.dim = grid * grid * self._model.embed_dim

    def encode(self, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
        torch = self._torch
        out = []
        side = self.size // 14
        for i in range(0, len(images), batch_size):
            x = torch.as_tensor(np.asarray(images[i:i + batch_size]), device=self.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = torch.nn.functional.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
            mean = torch.as_tensor(IMAGENET_MEAN, device=self.device)[None, :, None, None]
            std = torch.as_tensor(IMAGENET_STD, device=self.device)[None, :, None, None]
            with torch.no_grad():
                tokens = self._model.forward_features((x - mean) / std)[:, self._prefix:]
                patches = tokens.reshape(len(x), side, side, -1).permute(0, 3, 1, 2)
                pooled = torch.nn.functional.adaptive_avg_pool2d(patches, self.grid)
            out.append(pooled.flatten(1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)


_ENCODERS: dict[tuple, DinoEncoder] = {}


def get_encoder(size: int, grid: int, pretrained: bool = True, device: str = "auto") -> DinoEncoder:
    key = (size, grid, pretrained, device)
    if key not in _ENCODERS:
        _ENCODERS[key] = DinoEncoder(size=size, grid=grid, device=device, pretrained=pretrained)
    return _ENCODERS[key]


def fit_pca(features: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """! (mean, components (dim, D)) of the top principal directions."""
    mean = features.mean(0)
    _, _, vt = np.linalg.svd(features - mean, full_matrices=False)
    return mean.astype(np.float32), vt[:dim].astype(np.float32)


class LatentSpace:
    """! Maps per-camera DINOv2 features and proprioception to z, and stores the cost scales."""

    def __init__(self, cameras, pca: dict, *, size: int, grid: int, pretrained: bool,
                 z_scale: np.ndarray, kappa: float, use_proprio: bool = True,
                 z_low=None, z_high=None, cost_range=None):
        self.cameras = tuple(cameras)
        self.pca = {c: (np.asarray(m, np.float32), np.asarray(v, np.float32)) for c, (m, v) in pca.items()}
        self.size, self.grid, self.pretrained = size, grid, pretrained
        self.z_scale = np.asarray(z_scale, np.float32)
        self.kappa = float(kappa)
        self.use_proprio = use_proprio
        self.z_low = None if z_low is None else np.asarray(z_low, np.float32)
        self.z_high = None if z_high is None else np.asarray(z_high, np.float32)
        self.cost_range = None if cost_range is None else tuple(float(c) for c in cost_range)

    def clamp(self, z: np.ndarray, margin: float = 0.1) -> np.ndarray:
        """! Keep z within the training range, widened by margin times that range."""
        if self.z_low is None:
            return z
        pad = margin * (self.z_high - self.z_low)
        return np.clip(z, self.z_low - pad, self.z_high + pad)

    def project(self, features: dict, proprio: np.ndarray) -> np.ndarray:
        """! z (N, d) from per-camera features (N, D) and proprio (N, 9)."""
        parts = [(features[c] - self.pca[c][0]) @ self.pca[c][1].T for c in self.cameras]
        if self.use_proprio:
            parts.append(np.asarray(proprio, np.float32))
        return np.concatenate(parts, axis=-1).astype(np.float32)

    def encode_state(self, state, encoder: DinoEncoder) -> np.ndarray:
        feats = {c: encoder.encode(state.images[c][None]) for c in self.cameras}
        return self.project(feats, state.proprio[None])[0]

    def distance(self, z: np.ndarray, z_goal: np.ndarray) -> np.ndarray:
        """! Mean squared scaled distance over latent dimensions."""
        return np.mean(((z - z_goal) / self.z_scale) ** 2, axis=-1)

    def save(self, path: Path) -> None:
        arrays = {"z_scale": self.z_scale}
        if self.z_low is not None:
            arrays["z_low"], arrays["z_high"] = self.z_low, self.z_high
        for c, (m, v) in self.pca.items():
            arrays[f"pca_mean_{c}"], arrays[f"pca_components_{c}"] = m, v
        meta = dict(cameras=list(self.cameras), size=self.size, grid=self.grid,
                    pretrained=self.pretrained, kappa=self.kappa, use_proprio=self.use_proprio,
                    cost_range=None if self.cost_range is None else list(self.cost_range))
        np.savez(path, **arrays, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> "LatentSpace":
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            pca = {c: (data[f"pca_mean_{c}"], data[f"pca_components_{c}"]) for c in meta["cameras"]}
            return cls(meta["cameras"], pca, size=meta["size"], grid=meta["grid"],
                       pretrained=meta["pretrained"], z_scale=data["z_scale"], kappa=meta["kappa"],
                       use_proprio=meta["use_proprio"],
                       z_low=data["z_low"] if "z_low" in data.files else None,
                       z_high=data["z_high"] if "z_high" in data.files else None,
                       cost_range=meta.get("cost_range"))


def fit_latent_dynamics(
    train: list[tuple[np.ndarray, np.ndarray]],
    val: list[tuple[np.ndarray, np.ndarray]],
    *,
    hidden=(128, 128),
    horizon: int = 5,
    seed: int = 0,
    epochs: int = 60,
    warmup: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
    stride: int = 2,
    patience: int = 10,
    device: str = "auto",
    verbose: bool = True,
) -> StateDynamicsMLP:
    """! Train z_{t+1} = z_t + f(z_t, u_t) with the multi-step loss; episodes are (z (T+1, d), u (T, 4)).

    Errors at each predicted step are scaled by the per-dimension standard deviation of
    the one-step change, as in world_model.multistep. Returns the weights with the
    lowest validation loss as a StateDynamicsMLP (inputs [z, u], outputs the change in z).
    """
    import torch
    from torch import nn

    from world_model.multistep import pick_device

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)
    x = np.concatenate([np.concatenate([z[:-1], u], axis=1) for z, u in train])
    y = np.concatenate([z[1:] - z[:-1] for z, _ in train])
    x_mean, x_std = x.mean(0), np.maximum(x.std(0), 1e-6)
    y_mean, y_std = y.mean(0), np.maximum(y.std(0), 1e-6)
    t = {k: torch.tensor(v, dtype=torch.float32, device=device)
         for k, v in dict(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std).items()}

    def windows(episodes, step):
        starts, acts, targets = [], [], []
        for z, u in episodes:
            for s in range(0, len(u) - horizon + 1, step):
                starts.append(z[s])
                acts.append(u[s:s + horizon])
                targets.append(z[s + 1:s + horizon + 1])
        return [torch.tensor(np.asarray(a, np.float32), device=device) for a in (starts, acts, targets)]

    layers, width = [], x.shape[1]
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    layers.append(nn.Linear(width, y.shape[1]))
    net = nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    def rollout_loss(z, acts, target, steps):
        total = 0.0
        for k in range(steps):
            inp = (torch.cat([z, acts[:, k]], dim=1) - t["x_mean"]) / t["x_std"]
            z = z + net(inp) * t["y_std"] + t["y_mean"]
            total = total + (((z - target[:, k]) / t["y_std"]) ** 2).mean()
        return total / steps

    train_w, val_w = windows(train, stride), windows(val, max(stride, 4))
    best, best_state, since, epoch = np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        steps = max(1, min(horizon, round(horizon * epoch / max(warmup, 1))))
        net.train()
        order = rng.permutation(len(train_w[0]))
        for i in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[i:i + batch_size], device=device)
            loss = rollout_loss(train_w[0][idx], train_w[1][idx], train_w[2][idx], steps)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(rollout_loss(*val_w, horizon))
        if verbose:
            print(f"  epoch {epoch:3d}  horizon {steps:2d}  val {horizon}-step loss {val_loss:.4f}", flush=True)
        if steps == horizon:
            if val_loss < best - 1e-4:
                best, since = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                since += 1
                if since >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    linear = [m for m in net if isinstance(m, nn.Linear)]
    return StateDynamicsMLP(
        [m.weight.detach().cpu().numpy().T for m in linear],
        [m.bias.detach().cpu().numpy() for m in linear],
        x_mean, x_std, y_mean, y_std,
        {"hidden": list(hidden), "trainer": "latent_multistep", "train_horizon": horizon,
         "epochs": epoch, "best_val_loss": float(best), "seed": seed, "latent_dim": int(y.shape[1])},
    )


class LatentWorldModel:
    """! A saved model directory: latent.npz, dynamics.npz (one model or an ensemble), cost_head.npz."""

    def __init__(self, space: LatentSpace, dynamics: StateDynamicsEnsemble, cost_head: StateDynamicsMLP):
        self.space, self.dynamics, self.cost_head = space, dynamics, cost_head

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.space.save(directory / "latent.npz")
        self.dynamics.save(directory / "dynamics.npz")
        self.cost_head.save(directory / "cost_head.npz")

    @classmethod
    def load(cls, directory: Path) -> "LatentWorldModel":
        directory = Path(directory)
        return cls(
            LatentSpace.load(directory / "latent.npz"),
            StateDynamicsEnsemble.load(directory / "dynamics.npz"),
            StateDynamicsMLP.load(directory / "cost_head.npz"),
        )

    def rollout(self, z0: np.ndarray, actions: np.ndarray):
        """! Yield (z (M, K, d), action (K, 4)) for each step of actions (K, H, 4) from z0 (d,)."""
        starts = np.broadcast_to(np.asarray(z0, np.float32), (actions.shape[0], len(z0)))
        yield from self.rollout_batch(starts, actions)

    def rollout_batch(self, starts: np.ndarray, actions: np.ndarray):
        """! Like rollout, but each of the K sequences starts from its own z: starts (K, d)."""
        m, k = len(self.dynamics), actions.shape[0]
        z = np.tile(np.asarray(starts, np.float32)[None], (m, 1, 1))
        for action in actions.swapaxes(0, 1):
            action = action.astype(np.float32)
            inputs = np.concatenate([z, np.broadcast_to(action, (m, k, action.shape[-1]))], axis=-1)
            z = self.space.clamp(z + self.dynamics.predict(inputs))
            yield z, action

    def predict_cost(self, z: np.ndarray) -> np.ndarray:
        """! Cost head output for z (..., d), kept within the range of real costs."""
        flat = self.cost_head.predict(z.reshape(-1, z.shape[-1]))[:, 0].reshape(z.shape[:-1])
        low, high = self.space.cost_range or (0.0, np.inf)
        return np.clip(flat, low, high)


_MODELS: dict[str, LatentWorldModel] = {}


def load_cached(directory) -> LatentWorldModel:
    key = str(Path(directory).resolve())
    if key not in _MODELS:
        _MODELS[key] = LatentWorldModel.load(Path(directory))
    return _MODELS[key]


def _render_goal(goal, cameras, env_name="panda_lift"):
    """! Goal images and proprio for a goal xyz (runs in a separate process; see LatentLiftModel)."""
    if env_name == "pick_place_can":
        from envs.pick_place_can.goal import goal_state_at
    else:
        from envs.panda_lift.goal import goal_state_at

    state = goal_state_at(np.asarray(goal, dtype=float), image_cameras=tuple(cameras))
    return {c: state.images[c] for c in cameras}, state.proprio


def render_goal_isolated(goal, cameras, env_name="panda_lift"):
    """! Render the goal observation in a separate Python process.

    The goal is rendered in a second simulator while the episode's simulator is open.
    On macOS, two offscreen renderers in one process corrupt each other: after the goal
    render, the episode's camera returned noise, so the planner saw garbage. A separate
    process (started with the same Python, results passed back through a file) avoids
    that on every platform and does not depend on how the calling script was started.
    """
    import json
    import subprocess
    import sys
    import tempfile

    root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys, json, numpy as np; sys.path.insert(0, sys.argv[4]); "
        "from world_model.latent import _render_goal; "
        "images, proprio = _render_goal(json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[5]); "
        "np.savez(sys.argv[3], proprio=proprio, **{'img_' + c: v for c, v in images.items()})"
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "goal.npz"
        result = subprocess.run(
            [sys.executable, "-c", code, json.dumps([float(v) for v in goal]),
             json.dumps(list(cameras)), str(out), root, env_name],
            capture_output=True, text=True,
        )
        if result.returncode != 0 or not out.exists():
            raise RuntimeError("Goal rendering failed:\n" + result.stderr[-2000:])
        with np.load(out) as data:
            return {c: data["img_" + c] for c in cameras}, data["proprio"]


def is_latent_model(path) -> bool:
    return Path(path).is_dir() and (Path(path) / "latent.npz").exists()


class ZReadout:
    """! Linear readout from z to the cube's position relative to the gripper (m), fit with simulator labels."""

    def __init__(self, z_mean, z_std, coef, intercept, metadata=None):
        self.z_mean, self.z_std = np.asarray(z_mean, np.float32), np.asarray(z_std, np.float32)
        self.coef, self.intercept = np.asarray(coef, np.float32), np.asarray(intercept, np.float32)
        self.metadata = dict(metadata or {})

    @classmethod
    def fit(cls, z: np.ndarray, offsets: np.ndarray, alpha: float = 1.0) -> "ZReadout":
        from sklearn.linear_model import Ridge

        mean, std = z.mean(0), z.std(0) + 1e-6
        ridge = Ridge(alpha=alpha).fit((z - mean) / std, offsets)
        return cls(mean, std, ridge.coef_, ridge.intercept_)

    def predict(self, z: np.ndarray) -> np.ndarray:
        return ((np.asarray(z, np.float32) - self.z_mean) / self.z_std) @ self.coef.T + self.intercept

    def save(self, path: Path) -> None:
        np.savez(path, z_mean=self.z_mean, z_std=self.z_std, coef=self.coef, intercept=self.intercept,
                 metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path: Path) -> "ZReadout":
        with np.load(path) as data:
            return cls(data["z_mean"], data["z_std"], data["coef"], data["intercept"],
                       json.loads(str(data["metadata"])))


class LatentLiftModel:
    """! Score action sequences in latent space with cost (3): no object poses at test time.

    The current z comes from the camera images and proprioception in the state; the
    privileged fields of the state are ignored.

    goal_final 0 adds the latent goal distance at every step of the horizon; goal_final 1
    adds it only at the last step (times the horizon length, so goal_weight keeps its
    scale), as in DINO-WM's planning objective. Summed over the horizon, it penalizes
    every step of a plan that goes down to the cube, because the arm low at the cube looks
    unlike the goal image (arm up, cube held), so hovering in the goal pose wins.

    state_cost 1 keeps the latent predictor but scores its predicted z with cost (1)
    instead of cost (3): the gripper position is the proprioception part of each predicted
    z, and the cube position is read out of it by a linear readout (z_readout.npz, from
    scripts.train_z_readout). The goal position is read out of z_goal the same way. This
    separates the latent predictor from the latent goal cost as causes of failure.
    """

    def __init__(self, goal: np.ndarray, *, model_path, goal_weight: float = 1.0,
                 cost_weight: float = 1.0, beta: float = 1e-4, uncertainty_weight: float = 0.0,
                 goal_final: float = 0.0, state_cost: float = 0.0, alpha: float = 1.0):
        self._model = load_cached(model_path)
        space = self._model.space
        self._encoder = get_encoder(space.size, space.grid, space.pretrained)
        images, proprio = render_goal_isolated(goal, space.cameras)
        feats = {c: self._encoder.encode(images[c][None]) for c in space.cameras}
        self._z_goal = space.project(feats, proprio[None])[0]
        self._goal_weight, self._cost_weight = goal_weight, cost_weight
        self._beta, self._uncertainty_weight = beta, uncertainty_weight
        self._goal_final = bool(goal_final)
        self._state_cost, self._alpha = bool(state_cost), alpha
        if self._state_cost:
            path = Path(model_path) / "z_readout.npz"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: run scripts.train_z_readout first")
            self._readout = ZReadout.load(path)
            self._ee = sum(space.pca[c][1].shape[0] for c in space.cameras)
            self._goal_pos = self._z_goal[self._ee:self._ee + 3] + self._readout.predict(self._z_goal[None])[0]

    def score_sequences(self, state, actions: np.ndarray) -> np.ndarray:
        space = self._model.space
        z0 = space.encode_state(state, self._encoder)
        costs = np.zeros(actions.shape[0])
        horizon = actions.shape[1]
        for step, (z, action) in enumerate(self._model.rollout(z0, actions)):
            m, k, d = z.shape
            if self._state_cost:
                offset = self._readout.predict(z.reshape(m * k, d)).reshape(m, k, 3)
                ee = z[..., self._ee:self._ee + 3]
                cube_to_goal = ee + offset - self._goal_pos
                state_term = (np.einsum("mkj,mkj->mk", cube_to_goal, cube_to_goal)
                              + self._alpha * np.einsum("mkj,mkj->mk", offset, offset)).mean(axis=0)
                costs += state_term + self._beta * np.einsum("kj,kj->k", action, action)
                continue
            goal_term = space.kappa * space.distance(z, self._z_goal).mean(axis=0)
            if self._goal_final:
                goal_term = goal_term * horizon if step == horizon - 1 else 0.0
            predicted = self._model.predict_cost(z).mean(axis=0)
            costs += (
                self._goal_weight * goal_term
                + self._cost_weight * predicted
                + self._beta * np.einsum("kj,kj->k", action, action)
            )
            if m > 1 and self._uncertainty_weight:
                costs += self._uncertainty_weight * space.kappa * np.mean(
                    z.var(axis=0) / space.z_scale ** 2, axis=-1
                )
        return costs


# Weights of the latent goal distance and the cost head in cost (3). On 8 development seeds
# (5-12) with the 750-episode model: goal 0.3 succeeded 4/8, goal 0.1 and 0.5 1/8 each,
# goal 1 with cost 3 or 10 0/2. A strong goal term makes the arm hover in the goal
# image's pose without the cube; without it the arm wanders off.
DEFAULT_GOAL_WEIGHT = 0.3
DEFAULT_COST_WEIGHT = 1.0


def latent_setup(env_name: str, model_path, uncertainty_weight: float | None = None) -> MPCSetup:
    """! The baseline's MPPI settings planning in latent space; the env must render the cameras."""
    if env_name != "panda_lift":
        raise ValueError(f"The latent world model exists only for panda_lift, not {env_name!r}")
    from mpc_baseline.models.panda_lift import MPC_SETUP as ANALYTICAL

    space = LatentSpace.load(Path(model_path) / "latent.npz")
    return MPCSetup(
        make_model=LatentLiftModel,
        model_kwargs={
            "model_path": str(model_path), "goal_weight": DEFAULT_GOAL_WEIGHT,
            "cost_weight": DEFAULT_COST_WEIGHT, "beta": 1e-4,
            "uncertainty_weight": 0.0 if uncertainty_weight is None else uncertainty_weight,
        },
        mppi=ANALYTICAL.mppi,
        env_kwargs={"image_cameras": space.cameras},
    )
