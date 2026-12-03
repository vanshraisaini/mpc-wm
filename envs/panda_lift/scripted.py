import numpy as np

from envs.panda_lift.env import DELTA_SCALE_M, LiftState


class ScriptedLiftPolicy:
    """! Diagnostic policy that approaches, closes, then lifts and holds the cube."""

    def __init__(self, goal: np.ndarray):
        self._goal = np.array(goal, dtype=float, copy=True)
        self._phase = "approach"
        self._cube_offset = np.zeros(3)

    def __call__(self, state: LiftState) -> np.ndarray:
        target = state.cube_pos.copy()
        if self._phase == "approach":
            target[2] += 0.08
            if np.linalg.norm(target - state.ee_pos) < 0.008 and state.gripper_opening > 0.07:
                self._phase = "descend"
        elif self._phase == "descend" and np.linalg.norm(target - state.ee_pos) < 0.004:
            self._phase = "close"

        if self._phase == "close" and state.grasped:
            self._phase = "lift"
        if self._phase == "lift":
            if state.grasped:
                self._cube_offset = state.cube_pos - state.ee_pos
            target = self._goal - self._cube_offset

        gripper = 1.0 if self._phase in ("close", "lift") else -1.0
        delta = np.clip(2.0 * (target - state.ee_pos) / DELTA_SCALE_M, -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], gripper])
