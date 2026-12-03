from dataclasses import dataclass, field
from functools import partial

import mujoco
import numpy as np
import robosuite


CONTROL_FREQ = 20
HORIZON = 200
DELTA_SCALE_M = 0.05
GOAL_HEIGHT_M = 0.10
HEIGHT_TOLERANCE_M = 0.02
SUCCESS_STEPS = 10


@dataclass
class LiftState:
    """! Measured world-frame xyz positions (m), total finger displacement (m), both-pad contact,
    and the end effector's displacement over the last control step (m).
    """

    ee_pos: np.ndarray
    cube_pos: np.ndarray
    gripper_opening: float
    grasped: bool
    ee_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))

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
    ):
        arm = robosuite.load_part_controller_config(default_controller="OSC_POSITION")
        arm.update(
            input_type="delta",
            input_ref_frame="world",
            impedance_mode="fixed",
            output_min=[-DELTA_SCALE_M] * 3,
            output_max=[DELTA_SCALE_M] * 3,
            gripper={"type": "GRIP"},
        )
        self._env = robosuite.make(
            "Lift",
            robots="Panda",
            controller_configs={"type": "BASIC", "body_parts": {"right": arm}},
            initialization_noise=None,
            has_renderer=False,
            has_offscreen_renderer=offscreen,
            use_camera_obs=False,
            control_freq=CONTROL_FREQ,
            horizon=HORIZON,
            hard_reset=False,
            seed=seed,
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
        arm = self._env.robots[0].part_controllers["right"]
        arm.update(force=True)
        # In robosuite 1.5.2, desired mode holds orientation for OSC_POSITION.
        # Use achieved mode for translation so each delta starts at the measured site.
        arm.reset_goal(goal_update_mode="desired")
        arm.compute_goal_pos = partial(arm.compute_goal_pos, goal_update_mode="achieved")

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
        finger_pos = obs["robot0_gripper_qpos"]
        ee_pos = obs["robot0_eef_pos"].copy()
        ee_vel = np.zeros(3) if self._prev_ee_pos is None else ee_pos - self._prev_ee_pos
        self._prev_ee_pos = ee_pos
        return LiftState(
            ee_pos=obs["robot0_eef_pos"],
            cube_pos=obs["cube_pos"],
            gripper_opening=float(finger_pos[0] - finger_pos[1]),
            grasped=self._env._check_grasp(self._env.robots[0].gripper["right"], self._env.cube),
            ee_vel=ee_vel,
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
