"""! Frozen DINOv2 encoder shared by the learned controller (world_model.dino_state).

- Encoder: frozen DINOv2 ViT-S/14 patch tokens (not the CLS token), as in DINO-WM
  (Zhou et al., arXiv 2411.04983). The patch grid is average-pooled to grid x grid cells,
  which keeps where things are; PCA fit on training frames then compresses each camera.
- Goal images are rendered by setting the simulator to the goal state, in a separate
  process (see render_goal_isolated).

Needs PyTorch and timm; pretrained weights download on first use.
"""

import json
from pathlib import Path

import numpy as np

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


def _render_goal(goal, cameras, env_name="panda_lift"):
    """! Goal images and proprio for a goal xyz (runs in a separate process; see render_goal_isolated)."""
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
        "from world_model.dino_features import _render_goal; "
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
