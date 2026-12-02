import unittest

import numpy as np

from mpc_baseline.analytical import AnalyticalLiftModel
from mpc_baseline.lift_env import LiftState


class TestAnalyticalLiftModel(unittest.TestCase):
    def test_free_approach_grasp_and_transport(self):
        state = LiftState(np.array([-0.03, 0.0, 0.0]), np.zeros(3), 0.0, False)
        model = AnalyticalLiftModel(np.array([0.0, 0.0, 0.05]), alpha=0.0, beta=0.0)
        actions = np.array([
            [[0.2, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
            [[0.8, 0.0, 0.0, -1.0], [0.0, 0.0, 1.0, 1.0]],
            [[0.8, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
        ])

        np.testing.assert_allclose(model.score_sequences(state, actions), [0.005, 0.005, 0.0025])

    def test_measured_grasp_and_release_before_motion(self):
        state = LiftState(np.array([0.03, 0.0, 0.0]), np.zeros(3), 0.08, True)
        model = AnalyticalLiftModel(np.array([0.0, 0.0, 0.05]), alpha=0.0, beta=0.0)
        actions = np.array([
            [[0.0, 0.0, 1.0, -1.0], [0.0, 0.0, 1.0, 1.0]],
            [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, -1.0]],
        ])

        np.testing.assert_allclose(model.score_sequences(state, actions), [0.005, 0.0])
        np.testing.assert_array_equal(state.ee_pos, [0.03, 0.0, 0.0])
        np.testing.assert_array_equal(state.cube_pos, [0.0, 0.0, 0.0])
        self.assertTrue(state.grasped)

    def test_cost_sums_post_transition_positions_and_all_four_action_values(self):
        state = LiftState(np.array([0.0, 0.0, 0.02]), np.zeros(3), 0.08, False)
        model = AnalyticalLiftModel(np.array([0.0, 0.0, 0.10]), alpha=2.0, beta=0.003)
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
