import unittest

import numpy as np

from envs.panda_lift import LiftState
from mpc_baseline.models.panda_lift import AnalyticalLiftModel

# Unit arm response keeps the arithmetic readable: each step moves 0.05 m * action.
DIRECT = {"alpha": 0.0, "beta": 0.0, "motion_gain": 1.0, "motion_lag": 0.0}


class TestAnalyticalLiftModel(unittest.TestCase):
    def test_grasp_forms_when_closing_fingers_pass_cube_width(self):
        model = AnalyticalLiftModel(np.array([0.0, 0.0, 0.05]), **DIRECT)
        hold_close = [0.0, 0.0, 0.0, 1.0]
        lift_close = [0.0, 0.0, 1.0, 1.0]
        actions = np.array([[hold_close, hold_close, hold_close, lift_close]])

        # 0.075 -> 0.068 -> 0.061 -> 0.054: contact on the third step, lift on the fourth.
        open_state = LiftState(np.zeros(3), np.zeros(3), 0.075, False)
        np.testing.assert_allclose(model.score_sequences(open_state, actions), [3 * 0.05**2])

        # Fingers already closed below the cube width cannot form a grasp.
        closed_state = LiftState(np.zeros(3), np.zeros(3), 0.03, False)
        np.testing.assert_allclose(model.score_sequences(closed_state, actions), [4 * 0.05**2])

    def test_grasp_requires_end_effector_within_radius(self):
        model = AnalyticalLiftModel(np.array([0.0, 0.0, 0.05]), grasp_radius=0.015, **DIRECT)
        state = LiftState(np.array([0.02, 0.0, 0.0]), np.zeros(3), 0.075, False)
        actions = np.array([[[0.0, 0.0, 0.0, 1.0]] * 3 + [[0.0, 0.0, 1.0, 1.0]]])

        np.testing.assert_allclose(model.score_sequences(state, actions), [4 * 0.05**2])

    def test_held_cube_releases_after_opening_margin(self):
        model = AnalyticalLiftModel(
            np.array([0.0, 0.0, 1.0]), release_rate=0.001, release_margin=0.0025, **DIRECT
        )
        state = LiftState(np.zeros(3), np.zeros(3), 0.059, True)
        open_lift = np.array([[[0.0, 0.0, 1.0, -1.0]] * 4])
        close_lift = np.array([[[0.0, 0.0, 1.0, 1.0]] * 4])

        # Openings 0.060, 0.061, 0.062: the cube rises for three steps, then stays.
        released = [0.95, 0.90, 0.85, 0.85]
        held = [0.95, 0.90, 0.85, 0.80]
        np.testing.assert_allclose(
            model.score_sequences(state, open_lift), [np.sum(np.square(released))]
        )
        np.testing.assert_allclose(
            model.score_sequences(state, close_lift), [np.sum(np.square(held))]
        )
        np.testing.assert_array_equal(state.cube_pos, [0.0, 0.0, 0.0])
        self.assertTrue(state.grasped)

    def test_arm_lag_carries_measured_velocity(self):
        model = AnalyticalLiftModel(
            np.array([1.0, 0.0, 0.0]), alpha=1.0, beta=0.0, motion_gain=1.0, motion_lag=0.5
        )
        state = LiftState(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.08, False,
                          ee_vel=np.array([0.02, 0.0, 0.0]))
        actions = np.zeros((1, 2, 4))
        actions[..., 3] = -1.0

        # Displacements 0.01 then 0.005 with zero command.
        np.testing.assert_allclose(model.score_sequences(state, actions), [0.99**2 + 0.985**2])

    def test_cost_sums_post_transition_positions_and_all_four_action_values(self):
        state = LiftState(np.array([0.0, 0.0, 0.02]), np.zeros(3), 0.08, False)
        model = AnalyticalLiftModel(
            np.array([0.0, 0.0, 0.10]), alpha=2.0, beta=0.003, motion_gain=1.0, motion_lag=0.0
        )
        actions = np.array([[[0.5, 0.0, 0.0, -1.0], [-0.5, 0.4, 0.0, 1.0]]])

        cube_goal_cost = 2 * 0.10**2
        ee_cube_cost = 0.025**2 + 0.02**2 + 0.02**2 + 0.02**2
        action_cost = 0.5**2 + 1.0 + 0.5**2 + 0.4**2 + 1.0
        self.assertAlmostEqual(
            model.score_sequences(state, actions)[0],
            cube_goal_cost + 2.0 * ee_cube_cost + 0.003 * action_cost,
        )


if __name__ == "__main__":
    unittest.main()
