"""! Goal observation for latent-space MPC: the grasped cube held at the episode's target height.

The proposal's latent cost (3) compares predicted latents with z_goal, the encoding of an
image of the grasped cube at the target height. goal_state renders that image by putting
the simulator in the goal state: in a fresh environment with the same reset seed (so the
cube starts in the same place), the scripted policy lifts the cube until the task's
success criterion holds, and the state at that step is returned. Privileged state is used
only to produce the goal; the planner sees just the images and proprioception.
"""

import numpy as np

from envs.panda_lift.env import IMAGE_SIZE, LiftEnv, LiftState
from envs.panda_lift.scripted import ScriptedLiftPolicy

DEFAULT_CAMERAS = ("agentview", "robot0_eye_in_hand")


def goal_state(
    seed: int,
    *,
    image_cameras: tuple[str, ...] = DEFAULT_CAMERAS,
    image_size: int = IMAGE_SIZE,
) -> tuple[LiftState, np.ndarray]:
    """! Return (state at the first successful step, episode goal xyz) for this reset seed.

    The state carries images and proprio for image_cameras. Raises RuntimeError if the
    scripted policy does not succeed within one episode.
    """
    env = LiftEnv(seed, image_cameras=image_cameras, image_size=image_size)
    try:
        state, goal = env.reset()
        policy = ScriptedLiftPolicy(goal)
        tracker = env.success_tracker(goal)
        for _ in range(env.episode_steps):
            state = env.step(policy(state))
            tracker.update(state)
            if tracker.succeeded:
                return state, goal
    finally:
        env.close()
    raise RuntimeError(f"Scripted policy did not reach the goal for reset seed {seed}")


def goal_state_at(
    goal: np.ndarray,
    *,
    image_cameras: tuple[str, ...] = DEFAULT_CAMERAS,
    image_size: int = IMAGE_SIZE,
) -> LiftState:
    """! Goal observation for a goal xyz alone, without the episode's reset seed.

    Places the cube on the table under the goal (setting the simulator state, as the
    proposal describes), then lifts it with the scripted policy until the success
    criterion holds. Planners that only receive the goal position use this to render
    the goal image.
    """
    goal = np.asarray(goal, dtype=float)
    env = LiftEnv(0, image_cameras=image_cameras, image_size=image_size)
    try:
        env.reset()
        sim, joint = env._env.sim, env._env.cube.joints[0]
        qpos = np.array(sim.data.get_joint_qpos(joint))
        qpos[:2] = goal[:2]
        sim.data.set_joint_qpos(joint, qpos)
        sim.data.set_joint_qvel(joint, np.zeros(6))
        sim.forward()
        state = env.step(np.array([0.0, 0.0, 0.0, -1.0]))
        policy = ScriptedLiftPolicy(goal)
        tracker = env.success_tracker(goal)
        for _ in range(env.episode_steps):
            state = env.step(policy(state))
            tracker.update(state)
            if tracker.succeeded:
                return state
    finally:
        env.close()
    raise RuntimeError(f"Scripted policy did not reach goal {np.round(goal, 3)}")
