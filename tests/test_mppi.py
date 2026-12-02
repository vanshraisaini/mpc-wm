import unittest

import numpy as np

from mpc_baseline.mppi import MPPI


class TestMPPI(unittest.TestCase):
    def test_weights_favor_lower_cost_and_actions_are_legal(self):
        planner = MPPI(seed=0, num_samples=128, horizon=3, temperature=0.02)
        state = object()
        expected_xyz = None

        def score_sequences(received_state, actions):
            nonlocal expected_xyz
            self.assertIs(received_state, state)
            self.assertEqual(actions.shape, (128, 3, 4))
            self.assertTrue(np.all(np.abs(actions[..., :3]) <= 1.0))
            self.assertTrue(np.all(np.abs(actions[..., 3]) == 1.0))
            first_step_cost = (actions[:, 0, 0] - 0.6) ** 2 + (actions[:, 0, 3] < 0.0)
            expected_xyz = np.average(
                actions[:, 0, :3], axis=0, weights=np.exp(-first_step_cost / 0.02)
            )
            return 10_000.0 + first_step_cost

        action = planner.plan(state, score_sequences)

        np.testing.assert_allclose(action[:3], expected_xyz)
        self.assertGreater(action[0], 0.4)
        self.assertEqual(action[3], 1.0)

    def test_warm_start_shifts_and_reset_clears_it(self):
        planner = MPPI(seed=0, num_samples=128, horizon=3)
        chosen_plan = None
        nominal_plans = []

        def score_sequences(state, actions):
            nonlocal chosen_plan
            nominal_plans.append(actions[0].copy())
            candidate = np.flatnonzero(actions[:, -1, 3] > 0.0)[0]
            chosen_plan = actions[candidate].copy()
            costs = np.full(len(actions), 10_000.0)
            costs[candidate] = 0.0
            return costs

        action = planner.plan(None, score_sequences)
        np.testing.assert_array_equal(action, chosen_plan[0])
        expected_shift = np.vstack([chosen_plan[1:], [0.0, 0.0, 0.0, 1.0]])
        planner.plan(None, score_sequences)

        open_plan = np.tile([0.0, 0.0, 0.0, -1.0], (3, 1))
        np.testing.assert_array_equal(nominal_plans[0], open_plan)
        np.testing.assert_array_equal(nominal_plans[1], expected_shift)

        planner.reset()
        planner.plan(None, score_sequences)
        np.testing.assert_array_equal(nominal_plans[2], open_plan)

    def test_equal_seeds_reproduce_actions_across_calls_and_reset(self):
        first = MPPI(seed=42, num_samples=64, horizon=4)
        second = MPPI(seed=42, num_samples=64, horizon=4)

        def score_sequences(state, actions):
            return np.sum((actions[..., 0] - 0.3) ** 2, axis=1)

        before_reset = first.plan(None, score_sequences)
        np.testing.assert_array_equal(before_reset, second.plan(None, score_sequences))
        for planner in (first, second):
            planner.reset()

        after_reset = first.plan(None, score_sequences)
        np.testing.assert_array_equal(after_reset, second.plan(None, score_sequences))
        self.assertFalse(np.array_equal(before_reset, after_reset))


if __name__ == "__main__":
    unittest.main()
