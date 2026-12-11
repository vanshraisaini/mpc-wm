"""! Goal observation for PickPlaceCan: the can released in its compartment of the right bin.

As for Panda Lift (envs.panda_lift.goal), the goal image is rendered by putting the
simulator in the goal state: the scripted policy places the can until the task's success
criterion holds, and the state at that step is returned. Privileged state is used only to
produce the goal; planners see just the images and proprioception.
"""

import numpy as np

from envs.pick_place_can.env import IMAGE_SIZE, CanEnv, CanState
from envs.pick_place_can.scripted import ScriptedCanPolicy

DEFAULT_CAMERAS = ("agentview", "robot0_eye_in_hand")
# Reset seeds tried in turn by goal_state_at, in case the scripted policy misses on one.
FALLBACK_SEEDS = (0, 1, 2, 3, 4)


# Zero-motion steps with the gripper open after centering the can, so it settles and the
# cameras show it at rest.
SETTLE_STEPS = 5


def _place(env: CanEnv, goal: np.ndarray | None) -> tuple[CanState, np.ndarray] | None:
    state, episode_goal = env.reset()
    goal = episode_goal if goal is None else np.asarray(goal, dtype=float)
    policy = ScriptedCanPolicy(goal)
    tracker = env.success_tracker(goal)
    for _ in range(env.episode_steps):
        state = env.step(policy(state))
        tracker.update(state)
        if tracker.succeeded:
            return _center(env, goal), episode_goal
    return None


def _center(env: CanEnv, goal: np.ndarray) -> CanState:
    """! Move the released can to the compartment center (setting the simulator state, as for
    Panda Lift's goal) and let it settle, so the goal image shows the goal position itself
    rather than wherever the scripted release happened to land inside the compartment."""
    sim, joint = env._env.sim, env._can.joints[0]
    qpos = np.array(sim.data.get_joint_qpos(joint))
    qpos[:2] = goal[:2]
    sim.data.set_joint_qpos(joint, qpos)
    sim.data.set_joint_qvel(joint, np.zeros(6))
    sim.forward()
    state = None
    for _ in range(SETTLE_STEPS):
        state = env.step(np.array([0.0, 0.0, 0.0, -1.0]))
    return state


def goal_state(
    seed: int,
    *,
    image_cameras: tuple[str, ...] = DEFAULT_CAMERAS,
    image_size: int = IMAGE_SIZE,
) -> tuple[CanState, np.ndarray]:
    """! Return (goal state, episode goal xyz) for this reset seed: the can placed by the
    scripted policy, then centered in its compartment (see _center).

    Raises RuntimeError if the scripted policy does not succeed within one episode.
    """
    env = CanEnv(seed, image_cameras=image_cameras, image_size=image_size)
    try:
        result = _place(env, None)
    finally:
        env.close()
    if result is None:
        raise RuntimeError(f"Scripted policy did not place the can for reset seed {seed}")
    return result


def goal_state_at(
    goal: np.ndarray,
    *,
    image_cameras: tuple[str, ...] = DEFAULT_CAMERAS,
    image_size: int = IMAGE_SIZE,
) -> CanState:
    """! Goal observation for a goal xyz alone, without the episode's reset seed.

    The compartment is the same in every episode, so the can is placed there from the
    start position of a fixed reset seed (the next one if the scripted policy misses).
    """
    for seed in FALLBACK_SEEDS:
        env = CanEnv(seed, image_cameras=image_cameras, image_size=image_size)
        try:
            result = _place(env, goal)
        finally:
            env.close()
        if result is not None:
            return result[0]
    raise RuntimeError(f"Scripted policy did not place the can at {np.round(goal, 3)}")
