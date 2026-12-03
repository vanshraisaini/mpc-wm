import numpy as np

from envs.panda_lift.env import LiftState
from mpc_baseline.models.base import MPCSetup
from mpc_baseline.models.grasp_dynamics import GraspDynamics, GraspRollout
from mpc_baseline.planners.mppi import MPPIConfig


class AnalyticalLiftModel:
    """! Score Panda Lift action sequences with GraspDynamics and a free cube.

    Dynamics defaults are fit to robosuite 1.5.2 Panda Lift; see GraspDynamics for their
    meaning. The cube stays where it is unless held. Each step costs the squared
    cube-to-goal distance, alpha times the squared end-effector-to-cube distance, and
    beta times the squared action.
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
        self._dynamics = GraspDynamics(
            object_width=cube_width,
            grasp_radius=grasp_radius,
            motion_gain=motion_gain,
            motion_lag=motion_lag,
            gripper_rate=gripper_rate,
            release_rate=release_rate,
            release_margin=release_margin,
            max_opening=max_opening,
        )

    def score_sequences(self, state: LiftState, actions: np.ndarray) -> np.ndarray:
        """! Return K summed post-step costs for actions of shape (K, H, 4).

        Actions are normalized xyz deltas followed by -1 open or +1 close. The measured
        end-effector velocity, finger opening, and pad contacts initialize the rollout.
        """
        rollout = GraspRollout(
            self._dynamics,
            actions.shape[0],
            ee_pos=state.ee_pos,
            obj_pos=state.cube_pos,
            ee_vel=state.ee_vel,
            opening=state.gripper_opening,
            grasped=state.grasped,
        )
        costs = np.zeros(actions.shape[0])
        for action in actions.swapaxes(0, 1):
            rollout.step(action)
            cube_to_goal = rollout.obj_pos - self._goal
            costs += (
                np.einsum("ij,ij->i", cube_to_goal, cube_to_goal)
                + self._alpha * rollout.ee_to_obj_sq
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
