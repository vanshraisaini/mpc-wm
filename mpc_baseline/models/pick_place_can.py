import numpy as np

from envs.pick_place_can.env import RELEASE_DISTANCE_M, CanState
from mpc_baseline.models.base import MPCSetup
from mpc_baseline.models.grasp_dynamics import GraspDynamics, GraspRollout
from mpc_baseline.planners.mppi import MPPIConfig


class AnalyticalCanModel:
    """! Score PickPlaceCan action sequences with GraspDynamics and a can that drops when released.

    The goal is the target compartment center at the can's resting height. Each step costs:
    - w_xy times the squared horizontal can-to-goal distance;
    - w_z times the squared distance from the can center to a reference height: carry_z
      while the can is farther than place_radius from the goal, else the resting height;
    - w_sweep times the squared horizontal arm motion while a held can is below clear_z,
      so the planner lifts the can over the bin walls before moving it sideways;
    - alpha times the squared end-effector-to-can distance while the can is free and away
      from the goal, to approach and grasp it;
    - w_hover times the squared depth of the end effector below hover_height above the can
      while it is free, unless the gripper is cleared to descend, so it comes down from
      above with open fingers instead of knocking the can over. The gripper becomes
      cleared once it is within align_radius of the can horizontally with the fingers
      open at least open_clearance, and stays cleared, through closing, while aligned;
    - drop_cost on every step after the can is released away from the goal, since a
      dropped can usually tips over and can no longer be grasped;
    - unplaced_cost unless the can is free, within place_radius of the goal, and the
      end effector is farther than robosuite's release distance from it;
    - beta times the squared action.
    """

    def __init__(
        self,
        goal: np.ndarray,
        *,
        w_xy: float = 1.0,
        w_z: float = 1.0,
        w_sweep: float = 100.0,
        alpha: float = 1.0,
        w_hover: float = 50.0,
        drop_cost: float = 0.05,
        beta: float = 1e-4,
        unplaced_cost: float = 0.01,
        carry_z: float = 1.0,
        clear_z: float = 0.95,
        place_radius: float = 0.06,
        hover_height: float = 0.10,
        align_radius: float = 0.02,
        open_clearance: float = 0.07,
        can_width: float = 0.050,
        release_margin: float = 0.0013,
        grasp_radius: float = 0.015,
    ):
        """! Set the world-frame goal xyz (m), objective weights, heights (m), and grasp settings."""
        self._goal = np.array(goal, dtype=float, copy=True)
        self._w_xy, self._w_z, self._w_sweep = w_xy, w_z, w_sweep
        self._alpha, self._beta, self._w_hover = alpha, beta, w_hover
        self._hover_height = hover_height
        self._align_radius_sq = align_radius**2
        self._open_clearance = open_clearance
        self._drop_cost = drop_cost
        self._unplaced_cost = unplaced_cost
        self._carry_z, self._clear_z = carry_z, clear_z
        self._place_radius_sq = place_radius**2
        self._release_distance_sq = RELEASE_DISTANCE_M**2
        self._dynamics = GraspDynamics(
            object_width=can_width, grasp_radius=grasp_radius, release_margin=release_margin
        )

    def score_sequences(self, state: CanState, actions: np.ndarray) -> np.ndarray:
        """! Return K summed post-step costs for actions of shape (K, H, 4)."""
        rollout = GraspRollout(
            self._dynamics,
            actions.shape[0],
            ee_pos=state.ee_pos,
            obj_pos=state.can_pos,
            ee_vel=state.ee_vel,
            opening=state.gripper_opening,
            grasped=state.grasped,
            rest_height=self._goal[2],
        )
        return self.score_rollout(rollout, actions)

    def score_rollout(self, rollout, actions: np.ndarray) -> np.ndarray:
        """! Summed post-step costs while stepping rollout through actions (K, H, 4).

        rollout is a GraspRollout or any object with the same attributes and step method,
        so a learned dynamics model can be scored with exactly this task cost.
        """
        costs = np.zeros(actions.shape[0])
        dropped = np.zeros(actions.shape[0], dtype=bool)
        # Without history, an aligned gripper already below hover height counts as cleared.
        cleared = self._aligned(rollout) & (
            (rollout.opening >= self._open_clearance)
            | (rollout.ee_pos[:, 2] < rollout.obj_pos[:, 2] + self._hover_height)
        )
        for action in actions.swapaxes(0, 1):
            was_held = rollout.grasped.copy()
            rollout.step(action)
            can = rollout.obj_pos
            xy_error = can[:, :2] - self._goal[:2]
            xy_error_sq = np.einsum("ij,ij->i", xy_error, xy_error)
            near_goal = xy_error_sq <= self._place_radius_sq
            z_ref = np.where(near_goal, self._goal[2], self._carry_z)
            low_carry = was_held & (can[:, 2] < self._clear_z)
            sweep_sq = np.einsum("ij,ij->i", rollout.ee_vel[:, :2], rollout.ee_vel[:, :2])
            free = ~rollout.grasped
            placed = free & near_goal & (rollout.ee_to_obj_sq > self._release_distance_sq)
            cleared = self._aligned(rollout) & (cleared | (rollout.opening >= self._open_clearance))
            dropped |= was_held & free & ~near_goal
            below_hover = np.maximum(can[:, 2] + self._hover_height - rollout.ee_pos[:, 2], 0.0)
            costs += (
                self._w_xy * xy_error_sq
                + self._w_z * (can[:, 2] - z_ref) ** 2
                + self._w_sweep * sweep_sq * low_carry
                + self._alpha * rollout.ee_to_obj_sq * (free & ~near_goal)
                + self._w_hover * below_hover**2 * (free & ~near_goal & ~cleared)
                + self._drop_cost * dropped
                + self._unplaced_cost * ~placed
                + self._beta * np.einsum("ij,ij->i", action, action)
            )
        return costs

    def _aligned(self, rollout: GraspRollout) -> np.ndarray:
        ee_to_can_xy = rollout.ee_pos[:, :2] - rollout.obj_pos[:, :2]
        return np.einsum("ij,ij->i", ee_to_can_xy, ee_to_can_xy) <= self._align_radius_sq


MPC_SETUP = MPCSetup(
    make_model=AnalyticalCanModel,
    model_kwargs={},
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
