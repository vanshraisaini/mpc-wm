"""! Batched rollout of a Panda arm, parallel gripper, and one graspable object.

Shared by the analytical cost models of single-arm robosuite tasks that use
envs.robosuite_common's controller. Each model adds its own task cost on top.
"""

from dataclasses import dataclass

import numpy as np

from envs.robosuite_common import DELTA_SCALE_M


@dataclass(frozen=True)
class GraspDynamics:
    """! Arm, gripper, and grasp parameters, fit at 20 Hz with the OSC_POSITION controller.

    The arm follows a first-order lag: each step's end-effector displacement (m) is
    motion_lag * previous displacement + (1 - motion_lag) * motion_gain * commanded delta.
    Fingers close or open by gripper_rate (m of total opening) per step. A grasp forms when
    closing fingers pass object_width while the end effector is within grasp_radius of the
    object center. A held object is released only after the opening grows by
    release_margin, at release_rate per open step.
    """

    object_width: float
    grasp_radius: float = 0.015
    motion_gain: float = 0.26
    motion_lag: float = 0.45
    gripper_rate: float = 0.007
    release_rate: float = 0.0003
    release_margin: float = 0.0018
    max_opening: float = 0.08


class GraspRollout:
    """! K parallel predictions, started from one measured state and advanced one action at a time.

    Without rest_height a free object stays where it is. With rest_height a free object
    drops to that height (m) on the step it is released, as a can falls to the bin floor.
    """

    def __init__(
        self,
        dynamics: GraspDynamics,
        num_sequences: int,
        *,
        ee_pos: np.ndarray,
        obj_pos: np.ndarray,
        ee_vel: np.ndarray,
        opening: float,
        grasped: bool,
        rest_height: float | None = None,
    ):
        self._dynamics = dynamics
        self._drive = (1.0 - dynamics.motion_lag) * dynamics.motion_gain * DELTA_SCALE_M
        self._grasp_radius_sq = dynamics.grasp_radius**2
        self._rest_height = rest_height
        self.ee_pos = np.broadcast_to(ee_pos, (num_sequences, 3))
        self.obj_pos = np.broadcast_to(obj_pos, (num_sequences, 3))
        self.ee_vel = np.broadcast_to(ee_vel, (num_sequences, 3))
        self.opening = np.full(num_sequences, opening)
        self.grasped = np.full(num_sequences, grasped, dtype=bool)
        # A measured grasp holds at its measured opening, which may be below the object
        # width for an off-center grasp.
        self._held_width = np.full(num_sequences, min(opening, dynamics.object_width))
        if rest_height is not None:
            self.obj_pos = self.obj_pos.copy()
            self._drop_free_objects()
        self.ee_to_obj_sq = self._ee_to_obj_sq()

    def step(self, action: np.ndarray) -> None:
        """! Advance all K predictions by one (K, action_dim) action: xyz deltas, then gripper."""
        dyn = self._dynamics
        closing = action[:, 3] > 0.0
        self.ee_vel = dyn.motion_lag * self.ee_vel + self._drive * action[:, :3]
        self.ee_pos = self.ee_pos + self.ee_vel
        self.obj_pos = self.obj_pos + self.ee_vel * self.grasped[:, None]

        free_opening = np.clip(
            self.opening + np.where(closing, -dyn.gripper_rate, dyn.gripper_rate),
            0.0,
            dyn.max_opening,
        )
        held_opening = np.where(closing, self._held_width, self.opening + dyn.release_rate)
        next_opening = np.where(self.grasped, held_opening, free_opening)
        self.grasped &= next_opening <= self._held_width + dyn.release_margin
        if self._rest_height is not None:
            self._drop_free_objects()

        # A new grasp can move the object starting on the next step.
        self.ee_to_obj_sq = self._ee_to_obj_sq()
        contact = (
            ~self.grasped
            & closing
            & (self.opening >= dyn.object_width)
            & (next_opening <= dyn.object_width)
            & (self.ee_to_obj_sq <= self._grasp_radius_sq)
        )
        self.grasped |= contact
        self._held_width = np.where(contact, dyn.object_width, self._held_width)
        self.opening = np.where(contact, dyn.object_width, next_opening)

    def _ee_to_obj_sq(self) -> np.ndarray:
        ee_to_obj = self.ee_pos - self.obj_pos
        return np.einsum("ij,ij->i", ee_to_obj, ee_to_obj)

    def _drop_free_objects(self) -> None:
        self.obj_pos[:, 2] = np.where(self.grasped, self.obj_pos[:, 2], self._rest_height)
