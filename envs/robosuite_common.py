"""! Shared setup for single-arm Panda robosuite tasks with normalized [dx, dy, dz, gripper] actions."""

from functools import partial

import numpy as np
import robosuite


DELTA_SCALE_M = 0.05


def make_panda_osc_env(
    task: str,
    seed: int,
    *,
    control_freq: int,
    horizon: int,
    offscreen: bool,
    image_cameras: tuple[str, ...] = (),
    image_size: int = 84,
    **kwargs,
):
    """! Build a headless Panda task with world-frame OSC position deltas of up to 0.05 m per axis.

    The gripper opens at -1 and closes at +1. With image_cameras, every observation also
    holds an image_size x image_size RGB image per camera under "<camera>_image", which
    needs the offscreen renderer. Extra kwargs go to robosuite.make.
    """
    if image_cameras:
        kwargs.update(
            camera_names=list(image_cameras),
            camera_heights=image_size,
            camera_widths=image_size,
            camera_depths=False,
        )
    arm = robosuite.load_part_controller_config(default_controller="OSC_POSITION")
    arm.update(
        input_type="delta",
        input_ref_frame="world",
        impedance_mode="fixed",
        output_min=[-DELTA_SCALE_M] * 3,
        output_max=[DELTA_SCALE_M] * 3,
        gripper={"type": "GRIP"},
    )
    return robosuite.make(
        task,
        robots="Panda",
        controller_configs={"type": "BASIC", "body_parts": {"right": arm}},
        initialization_noise=None,
        has_renderer=False,
        has_offscreen_renderer=offscreen or bool(image_cameras),
        use_camera_obs=bool(image_cameras),
        control_freq=control_freq,
        horizon=horizon,
        hard_reset=False,
        seed=seed,
        **kwargs,
    )


def hold_orientation_after_reset(env) -> None:
    """! Call after env.reset(): hold the reset orientation and apply deltas from the measured site.

    In robosuite 1.5.2, desired mode holds orientation for OSC_POSITION. Achieved mode for
    translation makes each delta start at the measured site instead of accumulating.
    """
    arm = env.robots[0].part_controllers["right"]
    arm.update(force=True)
    arm.reset_goal(goal_update_mode="desired")
    arm.compute_goal_pos = partial(arm.compute_goal_pos, goal_update_mode="achieved")


def gripper_opening(obs: dict) -> float:
    """! Total finger displacement (m) from the gripper joint positions."""
    finger_pos = obs["robot0_gripper_qpos"]
    return float(finger_pos[0] - finger_pos[1])


def is_grasping(env, obj) -> bool:
    """! True when both finger pads touch obj."""
    return env._check_grasp(env.robots[0].gripper["right"], obj)


def camera_images(obs: dict, cameras: tuple[str, ...]) -> dict[str, np.ndarray]:
    """! RGB uint8 images of shape (H, W, 3) per camera, top row first.

    robosuite's default OpenGL convention returns images upside down, so flip them.
    """
    return {camera: obs[f"{camera}_image"][::-1].copy() for camera in cameras}


def proprioception(obs: dict) -> np.ndarray:
    """! [eef_pos(3), eef_quat(4), gripper_qpos(2)]: robot-only measurements, no object state."""
    return np.concatenate([
        obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
    ]).astype(np.float64)


def step_displacement(ee_pos: np.ndarray, prev_ee_pos: np.ndarray | None) -> np.ndarray:
    return np.zeros(3) if prev_ee_pos is None else ee_pos - prev_ee_pos
