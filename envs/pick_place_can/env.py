from dataclasses import dataclass, field

import mujoco
import numpy as np

from envs.robosuite_common import (
    DELTA_SCALE_M,
    camera_images,
    gripper_opening,
    hold_orientation_after_reset,
    is_grasping,
    make_panda_osc_env,
    proprioception,
    step_displacement,
)


CONTROL_FREQ = 20
# Matches the 400-step horizon of robomimic's Can demonstrations.
HORIZON = 400
# robosuite counts an object as placed only while the end effector is farther than this (m):
# 1 - tanh(10 d) < 0.6 in PickPlace._check_success.
RELEASE_DISTANCE_M = float(np.arctanh(0.4) / 10.0)
# Objects count as in a bin while their center is below the bin floor reference + 0.1 m.
BIN_HEIGHT_M = 0.1
# Observation size for learned models, as for Panda Lift.
IMAGE_SIZE = 84

__all__ = [
    "CONTROL_FREQ", "DELTA_SCALE_M", "HORIZON", "IMAGE_SIZE", "CanEnv", "CanState", "CanSuccess", "TargetBin",
]


@dataclass
class CanState:
    """! Measured world-frame xyz positions (m), total finger displacement (m), both-pad contact,
    and the end effector's displacement over the last control step (m).

    When the env is built with image_cameras, images maps each camera to an
    (IMAGE_SIZE, IMAGE_SIZE, 3) uint8 RGB image and proprio holds robot-only measurements
    (see envs.robosuite_common.proprioception). Learned models read only these two;
    can_pos and grasped are privileged and serve as training labels.
    """

    ee_pos: np.ndarray
    can_pos: np.ndarray
    gripper_opening: float
    grasped: bool
    ee_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    images: dict[str, np.ndarray] | None = field(default=None, compare=False)
    proprio: np.ndarray | None = field(default=None, compare=False)

    @property
    def obj_pos(self) -> np.ndarray:
        """! The manipulated object's position, under the name shared with LiftState."""
        return self.can_pos

    def as_array(self) -> np.ndarray:
        """! [ee_pos(3), can_pos(3), gripper_opening, grasped, ee_vel(3)] as float64."""
        return np.concatenate([
            self.ee_pos, self.can_pos, [self.gripper_opening, float(self.grasped)], self.ee_vel
        ])


@dataclass(frozen=True)
class TargetBin:
    """! The can's target compartment: xy bounds (m) and the floor reference height (m)."""

    x_low: float
    x_high: float
    y_low: float
    y_high: float
    floor_z: float

    def contains(self, pos: np.ndarray) -> bool:
        return bool(
            self.x_low < pos[0] < self.x_high
            and self.y_low < pos[1] < self.y_high
            and self.floor_z < pos[2] < self.floor_z + BIN_HEIGHT_M
        )


class CanSuccess:
    """! robosuite's PickPlaceCan criterion: the can is in its target compartment and released.

    Success latches on the first step that meets it, as robomimic ends an episode on success.
    """

    def __init__(self, target: TargetBin):
        self._target = target
        self.succeeded = False

    def update(self, state: CanState) -> None:
        released = np.linalg.norm(state.ee_pos - state.can_pos) > RELEASE_DISTANCE_M
        if released and self._target.contains(state.can_pos):
            self.succeeded = True


class CanEnv:
    """! Headless Panda PickPlaceCan with normalized [dx, dy, dz, gripper] actions in [-1, 1].

    The can starts anywhere in the left bin and must be placed in its compartment of the
    right bin. The goal is the compartment center at the can's resting height.
    """

    control_freq = CONTROL_FREQ
    episode_steps = HORIZON
    cameras = ("frontview", "birdview", "agentview")

    def __init__(
        self,
        seed: int,
        *,
        can_mass_scale: float = 1.0,
        can_friction_scale: float = 1.0,
        offscreen: bool = False,
        image_cameras: tuple[str, ...] = (),
        image_size: int = IMAGE_SIZE,
    ):
        """! image_cameras, for example ("agentview", "robot0_eye_in_hand"), adds image_size x
        image_size RGB images and proprioception to every state. The scales multiply the
        can's mass (and inertia) and its friction at every reset, for robustness conditions.
        """
        self.image_cameras = tuple(image_cameras)
        self._env = make_panda_osc_env(
            "PickPlaceCan", seed, control_freq=CONTROL_FREQ, horizon=HORIZON, offscreen=offscreen,
            image_cameras=self.image_cameras, image_size=image_size,
        )
        self._can = self._env.objects[self._env.object_id]
        model = self._env.sim.model._model
        self._can_body_id = model.body(self._can.root_body).id
        self._can_geom_ids = [model.geom(name).id for name in self._can.contact_geoms]
        self._nominal_can_mass = model.body_mass[self._can_body_id]
        self._nominal_can_inertia = model.body_inertia[self._can_body_id].copy()
        self._nominal_can_friction = model.geom_friction[self._can_geom_ids].copy()
        self._can_mass_scale, self._can_friction_scale = can_mass_scale, can_friction_scale
        self._prev_ee_pos = None
        self.target_bin = self._target_bin()

    @property
    def action_spec(self) -> tuple[np.ndarray, np.ndarray]:
        return self._env.action_spec

    def reset(self) -> tuple[CanState, np.ndarray]:
        """! Resample the can and return the measured state and episode goal xyz (m)."""
        self._apply_can_scales()
        obs = self._env.reset()
        hold_orientation_after_reset(self._env)
        self._prev_ee_pos = None
        state = self._measure(obs)
        goal = self._env.target_bin_placements[self._env.object_id].copy()
        # Both bins share a floor height, so the can's starting height is its resting height.
        goal[2] = state.can_pos[2]
        return state, goal

    def _apply_can_scales(self) -> None:
        model = self._env.sim.model._model
        body = self._can_body_id
        mass = self._nominal_can_mass * self._can_mass_scale
        if model.body_mass[body] != mass:
            model.body_mass[body] = mass
            model.body_inertia[body] = self._nominal_can_inertia * self._can_mass_scale
            # Recompute model constants without changing the live simulation data.
            mujoco.mj_setConst(model, mujoco.MjData(model))
        model.geom_friction[self._can_geom_ids] = self._nominal_can_friction * self._can_friction_scale

    def step(self, action: np.ndarray) -> CanState:
        """! Step at 20 Hz with xyz deltas of up to 0.05 m per axis, -1 open, +1 close."""
        obs, _, _, _ = self._env.step(action)
        return self._measure(obs)

    def success_tracker(self, goal: np.ndarray) -> CanSuccess:
        return CanSuccess(self.target_bin)

    def goal_distance(self, state: CanState, goal: np.ndarray) -> float:
        """! Euclidean can-to-goal distance (m)."""
        return float(np.linalg.norm(state.can_pos - goal))

    def render_frame(self, camera: str) -> np.ndarray:
        """! Render an RGB frame of shape (480, 640, 3) with offscreen enabled."""
        frame = self._env.sim.render(width=640, height=480, camera_name=camera)
        return frame[::-1].copy()  # OpenGL uses a bottom-left image origin.

    def close(self) -> None:
        self._env.close()

    def _target_bin(self) -> TargetBin:
        # Same compartment bounds as PickPlace.not_in_bin for the can's object id.
        env, bin_id = self._env, self._env.object_id
        x_low, y_low = env.bin2_pos[0], env.bin2_pos[1]
        if bin_id in (0, 2):
            x_low -= env.bin_size[0] / 2
        if bin_id < 2:
            y_low -= env.bin_size[1] / 2
        return TargetBin(
            float(x_low), float(x_low + env.bin_size[0] / 2),
            float(y_low), float(y_low + env.bin_size[1] / 2),
            float(env.bin2_pos[2]),
        )

    def _measure(self, obs: dict) -> CanState:
        ee_pos = obs["robot0_eef_pos"].copy()
        ee_vel = step_displacement(ee_pos, self._prev_ee_pos)
        self._prev_ee_pos = ee_pos
        return CanState(
            ee_pos=obs["robot0_eef_pos"],
            can_pos=obs["Can_pos"],
            gripper_opening=gripper_opening(obs),
            grasped=is_grasping(self._env, self._can),
            ee_vel=ee_vel,
            images=camera_images(obs, self.image_cameras) if self.image_cameras else None,
            proprio=proprioception(obs) if self.image_cameras else None,
        )
