import numpy as np

from envs.pick_place_can.env import DELTA_SCALE_M, CanState

# End-effector height (m) for carrying the can over the 0.90 m bin walls and dividers.
CARRY_Z = 1.02
# How far above its resting height the can is let go (m).
RELEASE_HEIGHT = 0.02
# The arm settles up to about 2 cm short near the edge of its reach, so a phase also ends
# once the end effector has stopped within LOOSE_TOLERANCE of its target.
SETTLED_SPEED = 0.001
LOOSE_TOLERANCE = 0.03


def _arrived(state: CanState, error: float, tolerance: float) -> bool:
    settled = np.linalg.norm(state.ee_vel) < SETTLED_SPEED
    return error < tolerance or (settled and error < LOOSE_TOLERANCE)


class ScriptedCanPolicy:
    """! Diagnostic policy: approach, grasp, lift, carry over the walls, lower, release, retreat."""

    def __init__(self, goal: np.ndarray):
        self._goal = np.array(goal, dtype=float, copy=True)
        self._phase = "approach"
        self._can_offset = np.zeros(3)
        self._release_steps = 0

    def __call__(self, state: CanState) -> np.ndarray:
        if self._phase == "approach":
            target = state.can_pos + [0.0, 0.0, 0.10]
            if _arrived(state, np.linalg.norm(target - state.ee_pos), 0.01) and state.gripper_opening > 0.07:
                self._phase = "descend"
        if self._phase == "descend":
            target = state.can_pos.copy()
            if _arrived(state, np.linalg.norm(target - state.ee_pos), 0.006):
                self._phase = "close"
        if self._phase == "close":
            target = state.can_pos.copy()
            if state.grasped:
                self._can_offset = state.can_pos - state.ee_pos
                self._phase = "lift"

        if self._phase in ("lift", "carry", "lower"):
            if state.grasped:
                self._can_offset = state.can_pos - state.ee_pos
            above_goal = self._goal - self._can_offset
            above_goal[2] = CARRY_Z
            if self._phase == "lift":
                target = np.array([state.ee_pos[0], state.ee_pos[1], CARRY_Z])
                if _arrived(state, abs(CARRY_Z - state.ee_pos[2]), 0.01):
                    self._phase = "carry"
            if self._phase == "carry":
                target = above_goal
                if _arrived(state, np.linalg.norm(target[:2] - state.ee_pos[:2]), 0.01):
                    self._phase = "lower"
            if self._phase == "lower":
                target = self._goal - self._can_offset + [0.0, 0.0, RELEASE_HEIGHT]
                if _arrived(state, abs(target[2] - state.ee_pos[2]), 0.006):
                    self._phase = "release"
        if self._phase == "release":
            target = state.ee_pos.copy()
            self._release_steps += 1
            if self._release_steps > 8:
                self._phase = "retreat"
        if self._phase == "retreat":
            target = state.ee_pos + [0.0, 0.0, 0.05]

        gripper = 1.0 if self._phase in ("close", "lift", "carry", "lower") else -1.0
        delta = np.clip(2.0 * (target - state.ee_pos) / DELTA_SCALE_M, -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], gripper])
