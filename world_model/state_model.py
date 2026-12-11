"""! Learned dynamics on ground-truth state, used inside the same MPPI (ablation a).

The proposal's ablation (a) replaces pixels with ground-truth state, keeping everything
else: a model learned from data predicts the next state, MPPI plans through it, and
cost (1) scores the predicted rollouts. Comparing it with the analytical baseline
separates the cost of learning dynamics from the cost of perception.

The model is a small MLP. Inputs are the end-effector position, the cube relative to
the end effector, the finger opening, the grasp flag, the end-effector velocity, and the
action. Outputs are the changes in end-effector position, cube position and finger
opening, and the next grasp flag. Training uses scikit-learn; planning runs the saved
weights in NumPy, so neither needs PyTorch.

Several models trained with different seeds form an ensemble (proposal section 3 and
ablation b). The planner rolls out every member, averages their costs, and adds
uncertainty_weight times how much the members disagree about where the cube and the
end effector go, so MPPI avoids action sequences the models are unsure about.

PickPlaceCan uses the same state layout (the can in place of the cube), so the same
model and trainers apply. Its learned planner (LearnedCanModel) scores the learned
rollouts with the PickPlaceCan baseline's own task cost, as Panda Lift uses cost (1).
"""

from pathlib import Path

import numpy as np

from envs.panda_lift.env import LiftState
from mpc_baseline.models.base import MPCSetup
from mpc_baseline.models.pick_place_can import AnalyticalCanModel

INPUT_NAMES = (
    "ee_x", "ee_y", "ee_z", "cube_rel_x", "cube_rel_y", "cube_rel_z",
    "opening", "grasped", "vel_x", "vel_y", "vel_z", "dx", "dy", "dz", "gripper",
)
OUTPUT_NAMES = (
    "d_ee_x", "d_ee_y", "d_ee_z", "d_cube_x", "d_cube_y", "d_cube_z", "d_opening", "grasped_next",
)
MAX_OPENING_M = 0.08
# Weight on ensemble disagreement (summed variance of predicted cube and end-effector
# positions, m^2) relative to cost (1). Near grasping, disagreement varies about 20-30x
# less than cost across MPPI samples, so a weight of 10 makes it count there while it
# stays negligible during the approach. Sweep it with --uncertainty-weight.
DEFAULT_UNCERTAINTY_WEIGHT = 10.0


def features(ee_pos, cube_pos, opening, grasped, ee_vel, action) -> np.ndarray:
    """! Model inputs, shape (..., 15), from batched state parts and actions."""
    return np.concatenate([
        ee_pos, cube_pos - ee_pos, np.asarray(opening)[..., None], np.asarray(grasped)[..., None],
        ee_vel, action,
    ], axis=-1)


def transitions_from_episodes(episodes) -> tuple[np.ndarray, np.ndarray]:
    """! (inputs, targets) for every step of every episode, from LiftState.as_array() rows."""
    inputs, targets = [], []
    for ep in episodes:
        s, s_next = ep.state[:-1], ep.state[1:]
        inputs.append(features(s[:, 0:3], s[:, 3:6], s[:, 6], s[:, 7], s[:, 8:11], ep.action))
        targets.append(np.concatenate([
            s_next[:, 0:3] - s[:, 0:3], s_next[:, 3:6] - s[:, 3:6],
            (s_next[:, 6] - s[:, 6])[:, None], s_next[:, 7:8],
        ], axis=1))
    return np.concatenate(inputs), np.concatenate(targets)


class StateDynamicsMLP:
    """! Batched NumPy forward pass of a trained MLP with input and output standardization."""

    def __init__(self, weights, biases, x_mean, x_std, y_mean, y_std, metadata=None):
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        self.x_mean, self.x_std = np.float32(x_mean), np.float32(x_std)
        self.y_mean, self.y_std = np.float32(y_mean), np.float32(y_std)
        self.metadata = dict(metadata or {})

    @classmethod
    def fit(
        cls, inputs: np.ndarray, targets: np.ndarray, *, hidden=(128, 128), seed: int = 0,
        max_iter: int = 200, verbose: bool = False,
    ) -> "StateDynamicsMLP":
        """! Train with scikit-learn's Adam on standardized inputs and targets, early stopping."""
        from sklearn.neural_network import MLPRegressor

        x_mean, x_std = inputs.mean(0), np.maximum(inputs.std(0), 1e-6)
        y_mean, y_std = targets.mean(0), np.maximum(targets.std(0), 1e-6)
        mlp = MLPRegressor(
            hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam",
            learning_rate_init=1e-3, batch_size=256, max_iter=max_iter, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=15, random_state=seed, verbose=verbose,
        )
        scaled = (targets - y_mean) / y_std
        mlp.fit((inputs - x_mean) / x_std, scaled[:, 0] if scaled.shape[1] == 1 else scaled)
        metadata = {"hidden": list(hidden), "epochs": int(mlp.n_iter_), "train_samples": len(inputs)}
        return cls(mlp.coefs_, mlp.intercepts_, x_mean, x_std, y_mean, y_std, metadata)

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """! Predicted targets, shape (N, 8), in physical units."""
        h = (np.asarray(inputs, dtype=np.float32) - self.x_mean) / self.x_std
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(h @ w + b, 0.0)
        return (h @ self.weights[-1] + self.biases[-1]) * self.y_std + self.y_mean

    def step(self, ee_pos, cube_pos, opening, grasped, ee_vel, action):
        """! One batched model step; returns the next (ee_pos, cube_pos, opening, grasped, ee_vel)."""
        out = self.predict(features(ee_pos, cube_pos, opening, grasped, ee_vel, action))
        d_ee = out[:, 0:3]
        return (
            ee_pos + d_ee,
            cube_pos + out[:, 3:6],
            np.clip(opening + out[:, 6], 0.0, MAX_OPENING_M),
            np.clip(out[:, 7], 0.0, 1.0),
            d_ee,
        )

    def save(self, path: Path) -> None:
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.biases)})
        np.savez(
            path, **arrays, x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean,
            y_std=self.y_std, metadata=json.dumps(self.metadata),
        )

    @classmethod
    def load(cls, path: Path) -> "StateDynamicsMLP":
        import json

        with np.load(path) as data:
            layers = sum(1 for key in data.files if key.startswith("w"))
            return cls(
                [data[f"w{i}"] for i in range(layers)], [data[f"b{i}"] for i in range(layers)],
                data["x_mean"], data["x_std"], data["y_mean"], data["y_std"],
                json.loads(str(data["metadata"])),
            )


class StateDynamicsEnsemble:
    """! Members trained with different seeds, evaluated together with batched matrix products.

    Arrays carry a leading member axis M: step takes and returns shapes (M, K, ...).
    A single saved model loads as an ensemble of one.
    """

    def __init__(self, members: list[StateDynamicsMLP]):
        if not members or len({len(m.weights) for m in members}) != 1:
            raise ValueError("Ensemble members must share one architecture")
        self.members = list(members)
        self._w = [np.stack([m.weights[i] for m in members]) for i in range(len(members[0].weights))]
        self._b = [np.stack([m.biases[i] for m in members])[:, None] for i in range(len(members[0].biases))]
        self._x_mean = np.stack([m.x_mean for m in members])[:, None]
        self._x_std = np.stack([m.x_std for m in members])[:, None]
        self._y_mean = np.stack([m.y_mean for m in members])[:, None]
        self._y_std = np.stack([m.y_std for m in members])[:, None]

    def __len__(self) -> int:
        return len(self.members)

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """! Inputs (M, K, 15) to predicted targets (M, K, 8), member j using its own weights."""
        h = (np.asarray(inputs, dtype=np.float32) - self._x_mean) / self._x_std
        for w, b in zip(self._w[:-1], self._b[:-1]):
            h = np.maximum(np.matmul(h, w) + b, 0.0)
        return (np.matmul(h, self._w[-1]) + self._b[-1]) * self._y_std + self._y_mean

    def step(self, ee_pos, cube_pos, opening, grasped, ee_vel, action):
        """! One step for every member; action (K, 4) is shared by all members."""
        action = np.broadcast_to(action, (len(self), *np.shape(action)))
        out = self.predict(features(ee_pos, cube_pos, opening, grasped, ee_vel, action))
        d_ee = out[..., 0:3]
        return (
            ee_pos + d_ee,
            cube_pos + out[..., 3:6],
            np.clip(opening + out[..., 6], 0.0, MAX_OPENING_M),
            np.clip(out[..., 7], 0.0, 1.0),
            d_ee,
        )

    def save(self, path: Path) -> None:
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"members": np.array(len(self))}
        for j, m in enumerate(self.members):
            arrays.update({f"m{j}_w{i}": w for i, w in enumerate(m.weights)})
            arrays.update({f"m{j}_b{i}": b for i, b in enumerate(m.biases)})
            arrays.update({
                f"m{j}_x_mean": m.x_mean, f"m{j}_x_std": m.x_std,
                f"m{j}_y_mean": m.y_mean, f"m{j}_y_std": m.y_std,
                f"m{j}_metadata": np.array(json.dumps(m.metadata)),
            })
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "StateDynamicsEnsemble":
        """! Load an ensemble file, or a single-model file as an ensemble of one."""
        import json

        with np.load(path) as data:
            if "members" not in data.files:
                return cls([StateDynamicsMLP.load(path)])
            members = []
            for j in range(int(data["members"])):
                layers = sum(1 for key in data.files if key.startswith(f"m{j}_w"))
                members.append(StateDynamicsMLP(
                    [data[f"m{j}_w{i}"] for i in range(layers)],
                    [data[f"m{j}_b{i}"] for i in range(layers)],
                    data[f"m{j}_x_mean"], data[f"m{j}_x_std"],
                    data[f"m{j}_y_mean"], data[f"m{j}_y_std"],
                    json.loads(str(data[f"m{j}_metadata"])),
                ))
        return cls(members)


_LOADED: dict[str, StateDynamicsEnsemble] = {}


def _load_cached(path) -> StateDynamicsEnsemble:
    key = str(Path(path).resolve())
    if key not in _LOADED:
        _LOADED[key] = StateDynamicsEnsemble.load(Path(path))
    return _LOADED[key]


class LearnedLiftModel:
    """! Score Panda Lift action sequences by rolling out learned dynamics (one model or an ensemble).

    Same cost as the analytical baseline, so only the dynamics differ: each step costs
    the squared cube-to-goal distance, alpha times the squared end-effector-to-cube
    distance, and beta times the squared action. With an ensemble, the cost is averaged
    over members, plus uncertainty_weight times the members' summed variance of predicted
    cube and end-effector positions at each step. A single model has zero variance.
    """

    def __init__(
        self, goal: np.ndarray, *, model_path, alpha: float = 1.0, beta: float = 1e-4,
        uncertainty_weight: float = DEFAULT_UNCERTAINTY_WEIGHT,
    ):
        self._goal = np.array(goal, dtype=np.float32)
        self._alpha, self._beta = alpha, beta
        self._uncertainty_weight = uncertainty_weight
        self._model = _load_cached(model_path)

    def score_sequences(self, state: LiftState, actions: np.ndarray) -> np.ndarray:
        """! Return K summed post-step costs for actions of shape (K, H, 4)."""
        m, k = len(self._model), actions.shape[0]
        ee = np.tile(np.float32(state.ee_pos), (m, k, 1))
        cube = np.tile(np.float32(state.cube_pos), (m, k, 1))
        vel = np.tile(np.float32(state.ee_vel), (m, k, 1))
        opening = np.full((m, k), state.gripper_opening, dtype=np.float32)
        grasped = np.full((m, k), float(state.grasped), dtype=np.float32)
        costs = np.zeros(k)
        for action in actions.swapaxes(0, 1):
            action = action.astype(np.float32)
            ee, cube, opening, grasped, vel = self._model.step(ee, cube, opening, grasped, vel, action)
            cube_to_goal = cube - self._goal
            ee_to_cube = ee - cube
            member_costs = (
                np.einsum("mkj,mkj->mk", cube_to_goal, cube_to_goal)
                + self._alpha * np.einsum("mkj,mkj->mk", ee_to_cube, ee_to_cube)
            )
            costs += member_costs.mean(axis=0) + self._beta * np.einsum("kj,kj->k", action, action)
            if m > 1 and self._uncertainty_weight:
                spread = cube.var(axis=0).sum(axis=-1) + ee.var(axis=0).sum(axis=-1)
                costs += self._uncertainty_weight * spread
        return costs


class LearnedGraspRollout:
    """! Learned dynamics behind GraspRollout's interface, so task costs written for it apply.

    It holds M members x K sequences and exposes them flattened to M*K rows: ee_pos,
    obj_pos, ee_vel (M*K, 3), opening (M*K,), grasped (M*K,) bool, ee_to_obj_sq (M*K,).
    step takes (M*K, 4) actions, member-major (the K actions tiled M times). spread sums,
    per sequence and over steps, the members' variance of predicted object and
    end-effector positions (m^2); it stays zero for a single model.
    """

    def __init__(self, model: StateDynamicsEnsemble, num_sequences: int, *, ee_pos, obj_pos, ee_vel,
                 opening: float, grasped: bool, contact_radius: float | None = None):
        m, k = len(model), num_sequences
        self._model, self._m, self._k = model, m, k
        self._contact_radius = contact_radius
        self._ee = np.tile(np.float32(ee_pos), (m, k, 1))
        self._obj = np.tile(np.float32(obj_pos), (m, k, 1))
        self._vel = np.tile(np.float32(ee_vel), (m, k, 1))
        self._opening = np.full((m, k), opening, dtype=np.float32)
        self._grasp = np.full((m, k), float(grasped), dtype=np.float32)
        self.spread = np.zeros(k)

    def _flat(self, a: np.ndarray) -> np.ndarray:
        return a.reshape(self._m * self._k, *a.shape[2:])

    @property
    def ee_pos(self) -> np.ndarray:
        return self._flat(self._ee)

    @property
    def obj_pos(self) -> np.ndarray:
        return self._flat(self._obj)

    @property
    def ee_vel(self) -> np.ndarray:
        return self._flat(self._vel)

    @property
    def opening(self) -> np.ndarray:
        return self._flat(self._opening)

    @property
    def grasped(self) -> np.ndarray:
        return self._flat(self._grasp) > 0.5

    @property
    def ee_to_obj_sq(self) -> np.ndarray:
        d = self.ee_pos - self.obj_pos
        return np.einsum("ij,ij->i", d, d)

    def step(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float32).reshape(self._m, self._k, -1)
        out = self._model.predict(features(self._ee, self._obj, self._opening, self._grasp, self._vel, action))
        was_held = self._grasp > 0.5
        self._vel = out[..., 0:3]
        self._ee = self._ee + self._vel
        obj_delta = out[..., 3:6]
        grasp = np.clip(out[..., 7], 0.0, 1.0)
        if self._contact_radius is not None:
            # A free object moves only when the gripper is touching it, and can only be
            # grasped there, as the analytical model assumes.
            far = np.linalg.norm(self._ee - self._obj, axis=-1) > self._contact_radius
            obj_delta = np.where((far & ~was_held)[..., None], 0.0, obj_delta)
            grasp = np.where(far & ~was_held, 0.0, grasp)
        self._obj = self._obj + obj_delta
        self._opening = np.clip(self._opening + out[..., 6], 0.0, MAX_OPENING_M)
        self._grasp = grasp
        if self._m > 1:
            self.spread += self._obj.var(axis=0).sum(axis=-1) + self._ee.var(axis=0).sum(axis=-1)


class LearnedCanModel(AnalyticalCanModel):
    """! PickPlaceCan task cost (the baseline's) on rollouts of learned dynamics or an ensemble.

    Only the dynamics differ from the baseline. With an ensemble the cost is averaged
    over members, plus uncertainty_weight times their summed disagreement.
    """

    def __init__(self, goal, *, model_path, uncertainty_weight: float = DEFAULT_UNCERTAINTY_WEIGHT,
                 contact_radius: float | None = None, **cost_kwargs):
        """! contact_radius (m), when set, keeps a free can still in the learned rollouts unless
        the end effector is within that distance of it (see LearnedGraspRollout)."""
        super().__init__(goal, **cost_kwargs)
        self._model = _load_cached(model_path)
        self._uncertainty_weight = uncertainty_weight
        self._contact_radius = contact_radius

    def score_sequences(self, state, actions: np.ndarray) -> np.ndarray:
        m, k = len(self._model), actions.shape[0]
        rollout = LearnedGraspRollout(
            self._model, k, ee_pos=state.ee_pos, obj_pos=state.obj_pos, ee_vel=state.ee_vel,
            opening=state.gripper_opening, grasped=state.grasped, contact_radius=self._contact_radius,
        )
        costs = self.score_rollout(rollout, np.tile(actions, (m, 1, 1))).reshape(m, k).mean(axis=0)
        if m > 1 and self._uncertainty_weight:
            costs = costs + self._uncertainty_weight * rollout.spread
        return costs


LEARNED_ENVS = ("panda_lift", "pick_place_can")
# PickPlaceCan: a free can moves in the learned rollouts only when the end effector is this
# close (m). Without it the learned model lets the untouched can drift slightly with the arm,
# and since the can starts about 0.5 m from its goal, MPPI chased that drift instead of
# reaching for the can (true-state planner 0/2 on reset seed 800).
CAN_CONTACT_RADIUS_M = 0.05


def learned_setup(env_name: str, model_path, uncertainty_weight: float | None = None) -> MPCSetup:
    """! The env's MPPI settings with the learned model, so both planners share MPPI settings."""
    weight = DEFAULT_UNCERTAINTY_WEIGHT if uncertainty_weight is None else uncertainty_weight
    if env_name == "panda_lift":
        from mpc_baseline.models.panda_lift import MPC_SETUP as ANALYTICAL

        return MPCSetup(
            make_model=LearnedLiftModel,
            model_kwargs={
                "model_path": str(model_path), "alpha": 1.0, "beta": 1e-4, "uncertainty_weight": weight,
            },
            mppi=ANALYTICAL.mppi,
        )
    if env_name == "pick_place_can":
        from mpc_baseline.models.pick_place_can import MPC_SETUP as ANALYTICAL

        return MPCSetup(
            make_model=LearnedCanModel,
            model_kwargs={
                **ANALYTICAL.model_kwargs, "model_path": str(model_path), "uncertainty_weight": weight,
                "contact_radius": CAN_CONTACT_RADIUS_M,
            },
            mppi=ANALYTICAL.mppi,
        )
    raise ValueError(f"Learned state dynamics exist for {LEARNED_ENVS}, not {env_name!r}")
