"""! Collect Panda Lift or PickPlaceCan rollouts for training world models, and read them back.

Each episode stores what the learned model may see (camera images, proprioception,
actions) and the privileged labels it is trained against (simulator state and the task
cost computed from it), plus the episode's goal images for z_goal. Data comes from
random, scripted (reach-grasp-lift), noisy scripted, and offset-grasp rollouts, plus
on-policy rounds that record the learned-model MPPI itself (proposal section 3).

HDF5 layout, one group per episode ("episode_0000", ...), T control steps (200 for Lift,
400 for PickPlaceCan); "cube" below is the can for PickPlaceCan:
    images/<camera>       (T+1, H, W, 3) uint8   observation before each action, then the last
    proprio               (T+1, 9)       float64  [eef_pos(3), eef_quat(4), gripper_qpos(2)]
    state                 (T+1, 11)      float64  privileged LiftState.as_array() (label only)
    cost                  (T+1,)         float64  state_cost of each state (label for the cost head)
    action                (T,   4)       float64  normalized [dx, dy, dz, gripper]
    goal_images/<camera>  (H, W, 3)      uint8    goal observation for z_goal
    goal_proprio          (9,)           float64
    attrs: reset_seed, policy, success, goal (xyz, m); the file's attrs name the env

With no cameras (--state-only), images, proprio and goal images are left out: that data
is for learned dynamics on ground-truth state (proposal ablation a).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from envs.panda_lift.env import IMAGE_SIZE
from envs.panda_lift.goal import DEFAULT_CAMERAS
from envs.policies import random_policy
from envs.rollout import Transition, run_episode
from mpc_baseline.benchmark import RESET_SEEDS as HELD_OUT_SEEDS

POLICIES = ("random", "scripted", "noisy_scripted", "offset_grasp", "mppi")
DATA_ENVS = ("panda_lift", "pick_place_can")
# Same alpha as the analytical baseline's cost (1), so the cost head learns the same objective.
COST_ALPHA = 1.0
STATE_LAYOUT = "ee_pos(3), cube_pos(3), gripper_opening, grasped, ee_vel(3)"
PROPRIO_LAYOUT = "eef_pos(3), eef_quat(4), gripper_qpos(2)"


def state_cost(state, goal: np.ndarray, alpha: float = COST_ALPHA) -> float:
    """! ||p_obj - p_goal||^2 + alpha ||p_ee - p_obj||^2: the state terms of cost (1)."""
    return float(
        np.sum((state.obj_pos - goal) ** 2) + alpha * np.sum((state.ee_pos - state.obj_pos) ** 2)
    )


def env_parts(env_name: str):
    """! (env class, scripted policy class, goal_state function, offset-grasp policy class)."""
    if env_name == "panda_lift":
        from envs.panda_lift import LiftEnv, ScriptedLiftPolicy
        from envs.panda_lift.goal import goal_state

        return LiftEnv, ScriptedLiftPolicy, goal_state, OffsetGraspPolicy
    if env_name == "pick_place_can":
        from envs.pick_place_can import CanEnv, ScriptedCanPolicy
        from envs.pick_place_can.goal import goal_state

        return CanEnv, ScriptedCanPolicy, goal_state, OffsetCanPolicy
    raise ValueError(f"No data collection for {env_name!r}; available: {DATA_ENVS}")


def check_seeds(seeds) -> None:
    """! Refuse the benchmark's held-out reset seeds, so training data never sees them."""
    overlap = sorted(set(seeds) & set(HELD_OUT_SEEDS))
    if overlap:
        raise ValueError(
            f"Reset seeds {overlap[0]}-{overlap[-1]} overlap the held-out benchmark seeds "
            f"{HELD_OUT_SEEDS[0]}-{HELD_OUT_SEEDS[-1]}; pick another range."
        )


def _noisy(policy: Callable, rng: np.random.Generator, noise: float, gripper_flip: float) -> Callable:
    """! Add Gaussian noise to the xyz command and flip the gripper with probability gripper_flip.

    Gripper flips make the scripted policy drop and re-grasp the cube, so the data shows
    what happens on release, not only successful lifts.
    """
    def act(state):
        action = np.array(policy(state), dtype=float)
        action[:3] = np.clip(action[:3] + rng.normal(0.0, noise, 3), -1.0, 1.0)
        if gripper_flip > 0.0 and rng.random() < gripper_flip:
            action[3] = -action[3]
        return action

    return act


class OffsetGraspPolicy:
    """! Reach-grasp-lift at a random offset from the cube center, then sometimes let go.

    Small offsets lift the cube; larger ones close beside or above it and miss. After a
    lift the gripper opens with probability release_prob, dropping the cube, and the
    policy tries again at a new offset. This shows the model misses, slips and drops,
    which plain scripted rollouts never do.
    """

    def __init__(self, goal, rng: np.random.Generator, noise: float, release_prob: float = 0.5):
        self._goal = np.asarray(goal, dtype=float)
        self._rng, self._noise, self._release_prob = rng, noise, release_prob
        self._start("approach")

    def _start(self, phase):
        if phase == "approach":
            self._offset = self._rng.uniform([-0.025, -0.025, -0.01], [0.025, 0.025, 0.05])
            self._hold_for = int(self._rng.integers(15, 60))
        self._phase, self._steps = phase, 0

    def __call__(self, state) -> np.ndarray:
        from envs.panda_lift.env import DELTA_SCALE_M

        self._steps += 1
        grasp_point = state.cube_pos + self._offset
        gripper = -1.0
        if self._phase == "approach":
            target = grasp_point + np.array([0.0, 0.0, 0.08])
            if np.linalg.norm(target - state.ee_pos) < 0.01 or self._steps > 60:
                self._start("descend")
        if self._phase == "descend":
            target = grasp_point
            if np.linalg.norm(target - state.ee_pos) < 0.006 or self._steps > 40:
                self._start("close")
        if self._phase == "close":
            target, gripper = state.ee_pos, 1.0
            if self._steps > 10:
                self._start("lift")
        if self._phase == "lift":
            target, gripper = self._goal, 1.0
            if self._steps > self._hold_for:
                self._start("release" if self._rng.random() < self._release_prob else "hold")
        if self._phase == "hold":
            target, gripper = self._goal, 1.0
        if self._phase == "release":
            target = state.ee_pos
            if self._steps > 10:
                self._start("approach")
        delta = np.clip(2.0 * (target - state.ee_pos) / DELTA_SCALE_M, -1.0, 1.0)
        delta = np.clip(delta + self._rng.normal(0.0, self._noise, 3), -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], gripper])


class OffsetCanPolicy:
    """! PickPlaceCan counterpart of OffsetGraspPolicy: off-center grasps, drops and re-grasps.

    It approaches from above at a random offset from the can center, closes, lifts over
    the bin walls, carries toward the goal compartment, lowers and releases. With
    probability release_prob it lets go at a random moment while lifting or carrying,
    dropping the can, and then tries again at a new offset. Small offsets hold the can;
    larger ones close beside it and miss, so the data shows misses, slips and drops.
    """

    def __init__(self, goal, rng: np.random.Generator, noise: float, release_prob: float = 0.4):
        self._goal = np.asarray(goal, dtype=float)
        self._rng, self._noise, self._release_prob = rng, noise, release_prob
        self._start("approach")

    def _start(self, phase):
        if phase == "approach":
            self._offset = self._rng.uniform([-0.025, -0.025, -0.01], [0.025, 0.025, 0.04])
            self._drop_at = int(self._rng.integers(5, 80)) if self._rng.random() < self._release_prob else None
            self._carried = 0
        self._phase, self._steps = phase, 0

    def __call__(self, state) -> np.ndarray:
        from envs.pick_place_can.env import DELTA_SCALE_M
        from envs.pick_place_can.scripted import CARRY_Z, RELEASE_HEIGHT

        self._steps += 1
        grasp_point = state.obj_pos + self._offset
        gripper = -1.0
        if self._phase == "approach":
            target = grasp_point + np.array([0.0, 0.0, 0.10])
            if np.linalg.norm(target - state.ee_pos) < 0.01 or self._steps > 60:
                self._start("descend")
        if self._phase == "descend":
            target = grasp_point
            if np.linalg.norm(target - state.ee_pos) < 0.006 or self._steps > 40:
                self._start("close")
        if self._phase == "close":
            target, gripper = state.ee_pos, 1.0
            if self._steps > 10:
                self._start("lift")
        if self._phase in ("lift", "carry", "lower"):
            gripper = 1.0
            self._carried += 1
            if self._drop_at is not None and self._carried >= self._drop_at:
                self._start("release")
        if self._phase == "lift":
            target = np.array([state.ee_pos[0], state.ee_pos[1], CARRY_Z])
            if abs(CARRY_Z - state.ee_pos[2]) < 0.01 or self._steps > 60:
                self._start("carry")
        if self._phase == "carry":
            target = np.array([self._goal[0], self._goal[1], CARRY_Z])
            if np.linalg.norm(target[:2] - state.ee_pos[:2]) < 0.01 or self._steps > 80:
                self._start("lower")
        if self._phase == "lower":
            target = self._goal + np.array([0.0, 0.0, RELEASE_HEIGHT])
            if abs(target[2] - state.ee_pos[2]) < 0.006 or self._steps > 60:
                self._start("release")
        if self._phase == "release":
            target = state.ee_pos
            if self._steps > 10:
                self._start("retreat")
        if self._phase == "retreat":
            target = state.ee_pos + np.array([0.0, 0.0, 0.05])
            if self._steps > 15:
                self._start("approach")
        delta = np.clip(2.0 * (target - state.ee_pos) / DELTA_SCALE_M, -1.0, 1.0)
        delta = np.clip(delta + self._rng.normal(0.0, self._noise, 3), -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], gripper])


@dataclass
class Episode:
    reset_seed: int
    policy: str
    success: bool
    goal: np.ndarray
    images: dict[str, np.ndarray]
    proprio: np.ndarray | None
    state: np.ndarray
    cost: np.ndarray
    action: np.ndarray
    goal_images: dict[str, np.ndarray] = field(default_factory=dict)
    goal_proprio: np.ndarray | None = None


def collect_episode(
    reset_seed: int,
    policy: str,
    *,
    env_name: str = "panda_lift",
    cameras: tuple[str, ...] = DEFAULT_CAMERAS,
    image_size: int = IMAGE_SIZE,
    noise: float = 0.3,
    gripper_flip: float = 0.0,
    goal_images: bool = True,
    model_path=None,
) -> Episode:
    """! Run one episode with the named policy and record observations, labels, and the goal.

    Noise for random and noisy_scripted actions is seeded from reset_seed, so an episode
    is reproducible from (reset_seed, policy, noise). With cameras=(), only state, cost
    and actions are recorded. The mppi policy plans through the learned model at
    model_path (the analytical model if None), with reset_seed as its planner seed: that
    is an on-policy round, recording the states the planner itself reaches.
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    check_seeds([reset_seed])
    env_cls, scripted_cls, goal_state, offset_cls = env_parts(env_name)
    rng = np.random.default_rng([reset_seed, POLICIES.index(policy)])
    env = env_cls(reset_seed, image_cameras=cameras, image_size=image_size)
    states: list = []
    actions: list[np.ndarray] = []
    goals: list[np.ndarray] = []

    def make_policy(goal):
        goals.append(goal)
        if policy == "random":
            return random_policy(env, rng)(goal)
        if policy == "offset_grasp":
            return offset_cls(goal, rng, noise)
        if policy == "mppi":
            from mpc_baseline.models import get_mpc_setup
            from mpc_baseline.policy import mppi_policy

            setup = get_mpc_setup(env_name, model_path)
            return mppi_policy(setup, planner_seed=reset_seed)(goal)
        scripted = scripted_cls(goal)
        return scripted if policy == "scripted" else _noisy(scripted, rng, noise, gripper_flip)

    def on_step(transition: Transition):
        if not states:
            states.append(transition.state)
        actions.append(np.asarray(transition.action, dtype=float))
        states.append(transition.next_state)

    try:
        result = run_episode(env, make_policy, on_step=on_step)
    finally:
        env.close()

    goal = goals[0]
    episode = Episode(
        reset_seed=reset_seed,
        policy=policy,
        success=result.success,
        goal=np.asarray(goal, dtype=float),
        images={c: np.stack([s.images[c] for s in states]) for c in cameras},
        proprio=np.stack([s.proprio for s in states]) if cameras else None,
        state=np.stack([s.as_array() for s in states]),
        cost=np.array([state_cost(s, goal) for s in states]),
        action=np.stack(actions),
    )
    if goal_images and cameras:
        target, _ = goal_state(reset_seed, image_cameras=cameras, image_size=image_size)
        episode.goal_images = dict(target.images)
        episode.goal_proprio = target.proprio
    return episode


class EpisodeWriter:
    """! Write episodes one at a time to a new HDF5 file (layout in this module's docstring).

    Writing each episode as it arrives keeps memory flat: 750 PickPlaceCan episodes with
    images are several gigabytes, too many to hold before writing.
    """

    def __init__(self, path: Path, *, cameras, image_size: int, noise: float, gripper_flip: float = 0.0,
                 model_path=None, env_name: str = "panda_lift"):
        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(path, "w")
        self._count = 0
        self._file.attrs.update(
            env=env_name,
            cameras=list(cameras),
            image_size=image_size,
            control_hz=env_parts(env_name)[0].control_freq,
            state_layout=STATE_LAYOUT,
            proprio_layout=PROPRIO_LAYOUT,
            cost="||cube_pos - goal||^2 + alpha * ||ee_pos - cube_pos||^2",
            cost_alpha=COST_ALPHA,
            noisy_scripted_noise=noise,
            noisy_scripted_gripper_flip=gripper_flip,
            mppi_model_path=str(model_path) if model_path is not None else "analytical",
        )

    def write(self, ep: Episode) -> None:
        group = self._file.create_group(f"episode_{self._count:04d}")
        self._count += 1
        group.attrs.update(reset_seed=ep.reset_seed, policy=ep.policy, success=ep.success, goal=ep.goal)
        for camera, frames in ep.images.items():
            group.create_dataset(
                f"images/{camera}", data=frames, compression="gzip", compression_opts=4,
                chunks=(1, *frames.shape[1:]),
            )
        for name in ("proprio", "state", "cost", "action"):
            if getattr(ep, name) is not None:
                group.create_dataset(name, data=getattr(ep, name))
        for camera, image in ep.goal_images.items():
            group.create_dataset(f"goal_images/{camera}", data=image)
        if ep.goal_proprio is not None:
            group.create_dataset("goal_proprio", data=ep.goal_proprio)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "EpisodeWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_episodes(
    path: Path, episodes: list[Episode], *, cameras, image_size: int, noise: float,
    gripper_flip: float = 0.0,
    model_path=None,
    env_name: str = "panda_lift",
) -> None:
    """! Write episodes to a new HDF5 file with the layout in this module's docstring."""
    with EpisodeWriter(path, cameras=cameras, image_size=image_size, noise=noise, gripper_flip=gripper_flip,
                       model_path=model_path, env_name=env_name) as writer:
        for ep in episodes:
            writer.write(ep)


def read_episodes(path: Path) -> list[Episode]:
    """! Load every episode of a file written by write_episodes into memory."""
    import h5py

    episodes = []
    with h5py.File(path, "r") as file:
        for name in sorted(file):
            group = file[name]
            episodes.append(Episode(
                reset_seed=int(group.attrs["reset_seed"]),
                policy=str(group.attrs["policy"]),
                success=bool(group.attrs["success"]),
                goal=np.array(group.attrs["goal"]),
                images={c: group[f"images/{c}"][()] for c in group.get("images", {})},
                proprio=group["proprio"][()] if "proprio" in group else None,
                state=group["state"][()],
                cost=group["cost"][()],
                action=group["action"][()],
                goal_images={c: group[f"goal_images/{c}"][()] for c in group.get("goal_images", {})},
                goal_proprio=group["goal_proprio"][()] if "goal_proprio" in group else None,
            ))
    return episodes
