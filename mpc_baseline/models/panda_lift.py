import numpy as np

from envs.panda_lift.env import DELTA_SCALE_M, LiftState
from mpc_baseline.models.base import MPCSetup
from mpc_baseline.planners.mppi import MPPIConfig


class AnalyticalLiftModel:
    """! Predict Panda Lift motion with a lagged arm, a finger-opening gripper, and a free cube.

    The arm follows a first-order lag: each step's end-effector displacement (m) is
    lag * previous displacement + (1 - lag) * gain * commanded delta. Fingers close or
    open by gripper_rate (m of total opening) per step. A grasp forms when closing
    fingers pass the cube width while the end effector is within grasp_radius of the
    cube center. A held cube is released only after the opening grows by
    release_margin, at release_rate per open step. Defaults are fit to robosuite 1.5.2
    Panda Lift at 20 Hz with the OSC_POSITION controller in LiftEnv.
    """

    def __init__(
        self,
        goal: np.ndarray,
        *,
        alpha: float = 1.0,
        beta: float = 1e-4,
        grasp_radius: float = 0.015,
        motion_gain: float = 0.26,
        motion_lag: float = 0.45,
        gripper_rate: float = 0.007,
        cube_width: float = 0.059,
        release_rate: float = 0.0003,
        release_margin: float = 0.0018,
        max_opening: float = 0.08,
    ):
        """! Set the world-frame goal xyz and grasp radius (m), objective weights, and dynamics."""
        self._goal = np.array(goal, dtype=float, copy=True)
        self._alpha = alpha
        self._beta = beta
        self._grasp_radius_sq = grasp_radius**2
        self._drive = (1.0 - motion_lag) * motion_gain * DELTA_SCALE_M
        self._lag = motion_lag
        self._gripper_rate = gripper_rate
        self._cube_width = cube_width
        self._release_rate = release_rate
        self._release_margin = release_margin
        self._max_opening = max_opening

    def score_sequences(self, state: LiftState, actions: np.ndarray) -> np.ndarray:
        """! Return K summed post-step costs for actions of shape (K, H, 4).

        Actions are normalized xyz deltas followed by -1 open or +1 close. The measured
        end-effector velocity, finger opening, and pad contacts initialize the rollout.
        """
        num_sequences = actions.shape[0]
        ee_pos = np.broadcast_to(state.ee_pos, (num_sequences, 3))
        cube_pos = np.broadcast_to(state.cube_pos, (num_sequences, 3))
        ee_vel = np.broadcast_to(state.ee_vel, (num_sequences, 3))
        opening = np.full(num_sequences, state.gripper_opening)
        grasped = np.full(num_sequences, state.grasped, dtype=bool)
        # A measured grasp holds at its measured opening, which may be below the cube
        # width for an off-center grasp.
        held_width = np.full(num_sequences, min(state.gripper_opening, self._cube_width))
        costs = np.zeros(num_sequences)

        for action in actions.swapaxes(0, 1):
            closing = action[:, 3] > 0.0
            ee_vel = self._lag * ee_vel + self._drive * action[:, :3]
            ee_pos = ee_pos + ee_vel
            cube_pos = cube_pos + ee_vel * grasped[:, None]

            free_opening = np.clip(
                opening + np.where(closing, -self._gripper_rate, self._gripper_rate),
                0.0,
                self._max_opening,
            )
            held_opening = np.where(closing, held_width, opening + self._release_rate)
            next_opening = np.where(grasped, held_opening, free_opening)
            grasped &= next_opening <= held_width + self._release_margin

            # A new grasp can move the cube starting on the next step.
            ee_to_cube = ee_pos - cube_pos
            ee_to_cube_sq = np.einsum("ij,ij->i", ee_to_cube, ee_to_cube)
            contact = (
                ~grasped
                & closing
                & (opening >= self._cube_width)
                & (next_opening <= self._cube_width)
                & (ee_to_cube_sq <= self._grasp_radius_sq)
            )
            grasped |= contact
            held_width = np.where(contact, self._cube_width, held_width)
            opening = np.where(contact, self._cube_width, next_opening)

            cube_to_goal = cube_pos - self._goal
            costs += (
                np.einsum("ij,ij->i", cube_to_goal, cube_to_goal)
                + self._alpha * ee_to_cube_sq
                + self._beta * np.einsum("ij,ij->i", action, action)
            )

        return costs


MPC_SETUP = MPCSetup(
    make_model=AnalyticalLiftModel,
    model_kwargs={"alpha": 1.0, "beta": 1e-4, "grasp_radius": 0.015},
    mppi=MPPIConfig(
        # Actions are [dx, dy, dz, gripper]; the gripper is binary and starts open.
        noise_scale=(0.45, 0.45, 0.45, 1.25),
        rest_action=(0.0, 0.0, 0.0, -1.0),
        binary_dims=(3,),
        num_samples=1024,
        horizon=14,
        temperature=0.003,
        correlation=0.85,
    ),
)
