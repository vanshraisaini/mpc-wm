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
