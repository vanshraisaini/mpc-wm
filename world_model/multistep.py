"""! Train learned Panda Lift dynamics with the proposal's multi-step loss (PyTorch).

One-step training (StateDynamicsMLP.fit) only ever shows the model true states. MPPI,
though, rolls the model forward 14 steps on its own predictions, so small errors pile
up, and the planner exploits wherever they pile up in its favor. The multi-step loss
trains on exactly that: from a true start state, the model predicts H steps ahead
feeding back its own predictions, and is penalized at every step (proposal section 3:
sum over k = 1..H of the prediction error at t + k).

The network is the same MLP as the one-step model and is returned as a
StateDynamicsMLP, so saving, ensembles, and MPPI planning work unchanged. Training
starts at a one-step horizon and lengthens it over the first warmup epochs, since a
fresh network's long rollouts are noise. PyTorch is needed only here, not for planning.

The rollout length matters. With 14 steps, the squared error over long rollouts rewards
predicting the average of uncertain outcomes: a grasp 2-3 cm off center that sometimes
holds becomes "the cube rises partway", and MPPI then settles for off-center grasps
(5/20 on held-out seeds). 5 steps keeps grasp outcomes sharp (19/20, versus 14/20 for
one-step training and 19/20 for the analytical model on the same 20 seeds).
"""

import numpy as np

from world_model.state_model import MAX_OPENING_M, StateDynamicsMLP, transitions_from_episodes


def _windows(episodes, horizon: int, stride: int):
    """! (start states (N, 11), actions (N, H, 4), true next states (N, H, 11)) for every window."""
    starts, actions, targets = [], [], []
    for ep in episodes:
        for t in range(0, len(ep.action) - horizon + 1, stride):
            starts.append(ep.state[t])
            actions.append(ep.action[t:t + horizon])
            targets.append(ep.state[t + 1:t + horizon + 1])
    return (
        np.asarray(starts, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


def pick_device(name: str = "auto") -> str:
    import torch

    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def fit_multistep(
    train_episodes,
    val_episodes,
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
    """! Train with the H-step loss and return the weights with the lowest validation loss.

    Errors at every predicted step are scaled by the standard deviation of the one-step
    change in that quantity, so step 1 matches the one-step loss and later steps measure
    how far the rollout has drifted in the same units.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(device)

    x, y = transitions_from_episodes(train_episodes)
    x_mean, x_std = x.mean(0), np.maximum(x.std(0), 1e-6)
    y_mean, y_std = y.mean(0), np.maximum(y.std(0), 1e-6)
    stats = {
        k: torch.tensor(v, dtype=torch.float32, device=device)
        for k, v in dict(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std).items()
    }

    layers, width = [], x.shape[1]
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    layers.append(nn.Linear(width, y.shape[1]))
    net = nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    def rollout_loss(start, acts, target, steps):
        ee, cube = start[:, 0:3], start[:, 3:6]
        opening, grasped, vel = start[:, 6], start[:, 7], start[:, 8:11]
        total = 0.0
        for k in range(steps):
            feats = torch.cat([
                ee, cube - ee, opening[:, None], grasped[:, None], vel, acts[:, k],
            ], dim=1)
            out = net((feats - stats["x_mean"]) / stats["x_std"]) * stats["y_std"] + stats["y_mean"]
            vel = out[:, 0:3]
            ee = ee + vel
            cube = cube + out[:, 3:6]
            opening = torch.clamp(opening + out[:, 6], 0.0, MAX_OPENING_M)
            grasped = torch.clamp(out[:, 7], 0.0, 1.0)
            true = target[:, k]
            err = torch.cat([
                (ee - true[:, 0:3]) / stats["y_std"][0:3],
                (cube - true[:, 3:6]) / stats["y_std"][3:6],
                ((opening - true[:, 6]) / stats["y_std"][6])[:, None],
                ((grasped - true[:, 7]) / stats["y_std"][7])[:, None],
            ], dim=1)
            total = total + (err ** 2).mean()
        return total / steps

    def to_device(arrays):
        return [torch.tensor(a, device=device) for a in arrays]

    train = to_device(_windows(train_episodes, horizon, stride))
    val = to_device(_windows(val_episodes, horizon, max(stride, 4)))
    best_loss, best_state, since_best, epoch = np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        steps = max(1, min(horizon, round(horizon * epoch / max(warmup, 1))))
        net.train()
        order = rng.permutation(len(train[0]))
        for i in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[i:i + batch_size], device=device)
            loss = rollout_loss(train[0][idx], train[1][idx], train[2][idx], steps)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(rollout_loss(*val, horizon))
        if verbose:
            print(f"  epoch {epoch:3d}  horizon {steps:2d}  val {horizon}-step loss {val_loss:.4f}", flush=True)
        if steps == horizon:
            if val_loss < best_loss - 1e-4:
                best_loss, since_best = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                since_best += 1
                if since_best >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)

    linear = [m for m in net if isinstance(m, nn.Linear)]
    return StateDynamicsMLP(
        [m.weight.detach().cpu().numpy().T for m in linear],
        [m.bias.detach().cpu().numpy() for m in linear],
        x_mean, x_std, y_mean, y_std,
        {
            "hidden": list(hidden), "trainer": "torch_multistep", "train_horizon": horizon,
            "epochs": epoch, "best_val_loss": float(best_loss), "device": device,
            "train_samples": len(x),
        },
    )
