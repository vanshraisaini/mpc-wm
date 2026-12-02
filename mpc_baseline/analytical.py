import numpy as np

from mpc_baseline.lift_env import DELTA_SCALE_M, LiftState


class AnalyticalLiftModel:
    """! Predict Panda Lift motion with a distance-based grasp and a stationary free cube."""

    def __init__(
        self,
        goal: np.ndarray,
        *,
        alpha: float = 1.0,
        beta: float = 1e-4,
        grasp_radius: float = 0.015,
    ):
        """! Set the world-frame goal xyz and grasp radius (m) and objective weights."""
        self._goal = np.array(goal, dtype=float, copy=True)
        self._alpha = alpha
        self._beta = beta
        self._grasp_radius_sq = grasp_radius**2

    def score_sequences(self, state: LiftState, actions: np.ndarray) -> np.ndarray:
        """! Return K summed post-step costs for actions of shape (K, H, 4).

        Actions are normalized xyz deltas followed by -1 open or +1 close.
        Measured contacts initialize the grasp state. Finger opening is descriptive.
        """
        num_sequences = actions.shape[0]
        ee_pos = np.broadcast_to(state.ee_pos, (num_sequences, 3))
        cube_pos = np.broadcast_to(state.cube_pos, (num_sequences, 3))
        grasped = np.full(num_sequences, state.grasped, dtype=bool)
        costs = np.zeros(num_sequences)

        for action in actions.swapaxes(0, 1):
            delta = action[:, :3] * DELTA_SCALE_M
            closing = action[:, 3] > 0.0
            grasped &= closing
            ee_pos = ee_pos + delta
            cube_pos = cube_pos + delta * grasped[:, None]

            # A new grasp can move the cube starting on the next step.
            ee_to_cube = ee_pos - cube_pos
            ee_to_cube_sq = np.einsum("ij,ij->i", ee_to_cube, ee_to_cube)
            grasped |= closing & (ee_to_cube_sq <= self._grasp_radius_sq)

            cube_to_goal = cube_pos - self._goal
            costs += (
                np.einsum("ij,ij->i", cube_to_goal, cube_to_goal)
                + self._alpha * ee_to_cube_sq
                + self._beta * np.einsum("ij,ij->i", action, action)
            )

        return costs
