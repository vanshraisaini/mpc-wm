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
HORIZON = 200
GOAL_HEIGHT_M = 0.10
HEIGHT_TOLERANCE_M = 0.02
SUCCESS_STEPS = 10
# Observation size for learned models (proposal: 84 x 84 RGB from agentview).
IMAGE_SIZE = 84


@dataclass
class LiftState:
    """! Measured world-frame xyz positions (m), total finger displacement (m), both-pad contact,
    and the end effector's displacement over the last control step (m).

    When the env is built with image_cameras, images maps each camera to an
    (IMAGE_SIZE, IMAGE_SIZE, 3) uint8 RGB image and proprio holds robot-only measurements
    (see envs.robosuite_common.proprioception). Learned models read only these two;
    cube_pos and grasped are privileged and serve as training labels.
    """

    ee_pos: np.ndarray
    cube_pos: np.ndarray
    gripper_opening: float
    grasped: bool
    ee_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    images: dict[str, np.ndarray] | None = field(default=None, compare=False)
    proprio: np.ndarray | None = field(default=None, compare=False)

    @property
    def obj_pos(self) -> np.ndarray:
        """! The manipulated object's position, under the name shared with CanState."""
        return self.cube_pos

    def as_array(self) -> np.ndarray:
        """! [ee_pos(3), cube_pos(3), gripper_opening, grasped, ee_vel(3)] as float64."""
        return np.concatenate([
            self.ee_pos, self.cube_pos, [self.gripper_opening, float(self.grasped)], self.ee_vel
        ])


class LiftEnv:
    """! Headless Panda Lift with normalized [dx, dy, dz, gripper] actions in [-1, 1]."""

    control_freq = CONTROL_FREQ
    episode_steps = HORIZON
    cameras = ("sideview", "agentview", "frontview")

    def __init__(
        self,
        seed: int,
        *,
        cube_mass_scale: float = 1.0,
        cube_friction_scale: float = 1.0,
        offscreen: bool = False,
        image_cameras: tuple[str, ...] = (),
        image_size: int = IMAGE_SIZE,
    ):
        """! image_cameras, for example ("agentview",) or ("agentview", "robot0_eye_in_hand"),
        adds image_size x image_size RGB images and proprioception to every state.
        """
        self.image_cameras = tuple(image_cameras)
        self._env = make_panda_osc_env(
            "Lift",
            seed,
            control_freq=CONTROL_FREQ,
            horizon=HORIZON,
            offscreen=offscreen,
            image_cameras=self.image_cameras,
            image_size=image_size,
        )
        self._cube_mass_scale = cube_mass_scale
        self._cube_friction_scale = cube_friction_scale
        model = self._env.sim.model._model
        self._cube_body_id = self._env.cube_body_id
        self._cube_geom_id = model.geom(self._env.cube.contact_geoms[0]).id
        self._nominal_cube_mass = model.body_mass[self._cube_body_id]
        self._nominal_cube_inertia = model.body_inertia[self._cube_body_id].copy()
        self._nominal_cube_friction = model.geom_friction[self._cube_geom_id].copy()
        self._prev_ee_pos = None

    @property
    def action_spec(self) -> tuple[np.ndarray, np.ndarray]:
        return self._env.action_spec

    def reset(self) -> tuple[LiftState, np.ndarray]:
        """! Resample the cube and return the measured state and episode goal xyz (m)."""
        self._apply_cube_scales()
        obs = self._env.reset()
        hold_orientation_after_reset(self._env)

        self._prev_ee_pos = None
        state = self._measure(obs)
        goal = state.cube_pos.copy()
        goal[2] = self._env.table_offset[2] + GOAL_HEIGHT_M
        return state, goal

    def _apply_cube_scales(self) -> None:
        model = self._env.sim.model._model
        body = self._cube_body_id
        mass = self._nominal_cube_mass * self._cube_mass_scale
        if model.body_mass[body] != mass:
            model.body_mass[body] = mass
            model.body_inertia[body] = self._nominal_cube_inertia * self._cube_mass_scale
            # Recompute model constants without changing the live simulation data.
            mujoco.mj_setConst(model, mujoco.MjData(model))
        model.geom_friction[self._cube_geom_id] = self._nominal_cube_friction * self._cube_friction_scale

    def step(self, action: np.ndarray) -> LiftState:
        """! Step at 20 Hz with xyz deltas of up to 0.05 m per axis, -1 open, +1 close."""
        obs, _, _, _ = self._env.step(action)
        return self._measure(obs)

    def success_tracker(self, goal: np.ndarray) -> "LiftSuccess":
        return LiftSuccess(goal[2])

    def goal_distance(self, state: LiftState, goal: np.ndarray) -> float:
        """! Euclidean cube-to-goal distance (m)."""
        return float(np.linalg.norm(state.cube_pos - goal))

    def render_frame(self, camera: str) -> np.ndarray:
        """! Render an RGB frame of shape (480, 640, 3) with offscreen enabled."""
        frame = self._env.sim.render(width=640, height=480, camera_name=camera)
        return frame[::-1].copy()  # OpenGL uses a bottom-left image origin.

    def close(self) -> None:
        self._env.close()

    def _measure(self, obs: dict) -> LiftState:
        ee_pos = obs["robot0_eef_pos"].copy()
        ee_vel = step_displacement(ee_pos, self._prev_ee_pos)
        self._prev_ee_pos = ee_pos
        return LiftState(
            ee_pos=obs["robot0_eef_pos"],
            cube_pos=obs["cube_pos"],
            gripper_opening=gripper_opening(obs),
            grasped=is_grasping(self._env, self._env.cube),
            ee_vel=ee_vel,
            images=camera_images(obs, self.image_cameras) if self.image_cameras else None,
            proprio=proprioception(obs) if self.image_cameras else None,
        )


class LiftSuccess:
    """! Record once the grasped cube stays within 0.02 m of the goal height for 10 steps."""

    def __init__(self, goal_height: float):
        self._min_height = goal_height - HEIGHT_TOLERANCE_M
        self._max_height = goal_height + HEIGHT_TOLERANCE_M
        self._consecutive_steps = 0
        self.succeeded = False

    def update(self, state: LiftState) -> None:
        if state.grasped and self._min_height <= state.cube_pos[2] <= self._max_height:
            self._consecutive_steps += 1
            if self._consecutive_steps == SUCCESS_STEPS:
                self.succeeded = True
        else:
            self._consecutive_steps = 0
