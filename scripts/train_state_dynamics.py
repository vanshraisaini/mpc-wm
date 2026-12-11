"""! Train learned dynamics on ground-truth state (proposal ablation a), for Panda Lift or PickPlaceCan.

Run from the repository root, after collecting state-only data:
    python -m scripts.train_state_dynamics --data results/panda_lift/data/lift_state.h5
With --seeds 0 1 2, one model is trained per seed (the proposal's three training seeds):
each is saved as <output>_s<seed>.npz, and all of them together as the ensemble <output>.
--trainer multistep uses the proposal's multi-step loss (needs PyTorch): the model is
trained on its own --train-horizon-step rollouts instead of single steps.
The environment is read from the data file. Multistep training runs until the validation
loss stops improving (or --epochs). Every 10th episode is held back for validation. The script reports one-step error and
14-step open-loop rollout error for the learned model and for the analytical baseline
model on those episodes, then saves the model for MPPI (see --model-path in
scripts.evaluate and scripts.benchmark).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mpc_baseline.models.grasp_dynamics import GraspRollout
from mpc_baseline.models.panda_lift import MPC_SETUP, AnalyticalLiftModel
from world_model.data import read_episodes


def data_env(paths) -> str:
    """! The env named in the data files' attributes (all files must agree)."""
    import h5py

    envs = set()
    for path in paths:
        with h5py.File(path, "r") as f:
            envs.add(str(f.attrs.get("env", "panda_lift")))
    if len(envs) != 1:
        raise ValueError(f"Data files mix environments: {sorted(envs)}")
    return envs.pop()


def analytical_rollout(env_name: str, s: np.ndarray, goal: np.ndarray) -> GraspRollout:
    """! The analytical baseline's dynamics started from state row s, for comparison."""
    if env_name == "pick_place_can":
        from mpc_baseline.models.pick_place_can import MPC_SETUP as CAN, AnalyticalCanModel

        dynamics, rest = AnalyticalCanModel(goal, **CAN.model_kwargs)._dynamics, float(goal[2])
    else:
        dynamics, rest = AnalyticalLiftModel(np.zeros(3), **MPC_SETUP.model_kwargs)._dynamics, None
    return GraspRollout(
        dynamics, 1, ee_pos=s[0:3], obj_pos=s[3:6], ee_vel=s[8:11], opening=float(s[6]),
        grasped=bool(s[7]), rest_height=rest,
    )
from world_model.state_model import (
    StateDynamicsEnsemble,
    StateDynamicsMLP,
    transitions_from_episodes,
)


def rollout_errors(model: StateDynamicsMLP, episodes, horizon: int, stride: int = 10,
                   env_name: str = "panda_lift") -> dict:
    """! Final-step ee and cube position errors (mm) after open-loop rollouts of `horizon` steps."""
    learned_err, analytical_err = {"ee": [], "cube": []}, {"ee": [], "cube": []}
    for ep in episodes:
        for t0 in range(0, len(ep.action) - horizon + 1, stride):
            s, actions, s_end = ep.state[t0], ep.action[t0:t0 + horizon], ep.state[t0 + horizon]
            ee, cube = s[None, 0:3], s[None, 3:6]
            opening, grasped, vel = s[None, 6], s[None, 7], s[None, 8:11]
            for action in actions:
                ee, cube, opening, grasped, vel = model.step(ee, cube, opening, grasped, vel, action[None])
            learned_err["ee"].append(np.linalg.norm(ee[0] - s_end[0:3]))
            learned_err["cube"].append(np.linalg.norm(cube[0] - s_end[3:6]))

            roll = analytical_rollout(env_name, s, ep.goal)
            for action in actions:
                roll.step(action[None])
            analytical_err["ee"].append(np.linalg.norm(roll.ee_pos[0] - s_end[0:3]))
            analytical_err["cube"].append(np.linalg.norm(roll.obj_pos[0] - s_end[3:6]))

    def stats(errors):
        return {
            part: {"median_mm": 1000 * float(np.median(v)), "p90_mm": 1000 * float(np.percentile(v, 90))}
            for part, v in errors.items()
        }

    return {"windows": len(learned_err["ee"]), "learned": stats(learned_err), "analytical": stats(analytical_err)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train learned state dynamics.")
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="State-only HDF5 file(s).")
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--seed", type=int, default=0, help="Seed for a single model.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Train one model per seed and an ensemble.")
    parser.add_argument("--horizon", type=int, default=MPC_SETUP.mppi.horizon, help="Rollout error horizon.")
    parser.add_argument(
        "--trainer", choices=("onestep", "multistep"), default="onestep",
        help="onestep: scikit-learn, single steps. multistep: PyTorch, loss over own rollouts.",
    )
    parser.add_argument(
        "--train-horizon", type=int, default=5,
        help="multistep rollout length. 5 planned far better than 14, which blurs grasp outcomes.",
    )
    parser.add_argument(
        "--epochs", type=int, default=300,
        help="Maximum epochs for multistep; training stops earlier once validation stops improving.",
    )
    parser.add_argument("--device", default="auto", help="multistep device: auto, cpu, cuda, or mps.")
    parser.add_argument(
        "--output", type=Path, default=Path("results/panda_lift/models/state_dynamics.npz")
    )
    args = parser.parse_args()

    args.env = data_env(args.data)
    episodes = [ep for path in args.data for ep in read_episodes(path)]
    val = episodes[::10]
    train = [ep for i, ep in enumerate(episodes) if i % 10]
    x_train, y_train = transitions_from_episodes(train)
    x_val, y_val = transitions_from_episodes(val)
    print(f"Environment: {args.env}")
    print(f"Training on {len(train)} episodes ({len(x_train)} steps), validating on {len(val)}", flush=True)

    seeds = args.seeds or [args.seed]
    members = []
    for seed in seeds:
        model = train_one(train, x_train, y_train, x_val, y_val, val, args, seed)
        path = args.output if len(seeds) == 1 else member_path(args.output, seed)
        model.save(path)
        path.with_suffix(".json").write_text(json.dumps(model.metadata, indent=2) + "\n")
        print(f"Saved model to {path}", flush=True)
        members.append(model)
    if len(members) > 1:
        StateDynamicsEnsemble(members).save(args.output)
        print(f"Saved {len(members)}-model ensemble to {args.output}")


def member_path(output: Path, seed: int) -> Path:
    return output.with_name(f"{output.stem}_s{seed}{output.suffix}")


def train_one(train, x_train, y_train, x_val, y_val, val, args, seed: int) -> StateDynamicsMLP:
    """! Fit one model, print its validation errors, and record them in its metadata."""
    if args.trainer == "multistep":
        from world_model.multistep import fit_multistep

        model = fit_multistep(
            train, val, hidden=args.hidden, horizon=args.train_horizon, seed=seed,
            epochs=args.epochs, device=args.device,
        )
    else:
        model = StateDynamicsMLP.fit(x_train, y_train, hidden=args.hidden, seed=seed)
    pred = model.predict(x_val)
    one_step = {
        "ee_rmse_mm": 1000 * float(np.sqrt(np.mean((pred[:, 0:3] - y_val[:, 0:3]) ** 2))),
        "cube_rmse_mm": 1000 * float(np.sqrt(np.mean((pred[:, 3:6] - y_val[:, 3:6]) ** 2))),
        "opening_rmse_mm": 1000 * float(np.sqrt(np.mean((pred[:, 6] - y_val[:, 6]) ** 2))),
        "grasp_accuracy": float(np.mean((pred[:, 7] > 0.5) == (y_val[:, 7] > 0.5))),
    }
    rollout = rollout_errors(model, val, args.horizon, env_name=args.env)
    model.metadata.update(
        env=args.env, seed=seed, data=[str(p) for p in args.data], train_episodes=len(train),
        val_episodes=len(val), one_step=one_step, rollout=rollout,
    )
    print(f"Seed {seed}: stopped after {model.metadata['epochs']} epochs")
    print("One-step validation error: " + ", ".join(
        f"{k} {v:.3f}" if "accuracy" not in k else f"{k} {v:.1%}" for k, v in one_step.items()
    ))
    print(f"{args.horizon}-step open-loop error on {rollout['windows']} validation windows (median / p90 mm):")
    for name in ("learned", "analytical"):
        r = rollout[name]
        print(
            f"  {name:<10} ee {r['ee']['median_mm']:.1f} / {r['ee']['p90_mm']:.1f}   "
            f"cube {r['cube']['median_mm']:.1f} / {r['cube']['p90_mm']:.1f}"
        )
    return model


if __name__ == "__main__":
    main()
