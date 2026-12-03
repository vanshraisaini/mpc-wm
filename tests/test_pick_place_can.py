import unittest

import numpy as np

from envs import get_spec
from envs.pick_place_can import CanEnv, CanState, CanSuccess, ScriptedCanPolicy, TargetBin
from envs.pick_place_can.env import RELEASE_DISTANCE_M
from mpc_baseline.models.pick_place_can import AnalyticalCanModel

TARGET = TargetBin(0.1, 0.3, 0.28, 0.5, 0.8)
GOAL = np.array([0.2, 0.4, 0.86])


def state(ee, can, *, opening=0.08, grasped=False):
    return CanState(np.array(ee, dtype=float), np.array(can, dtype=float), opening, grasped)


class TestCanSuccess(unittest.TestCase):
    def test_requires_can_in_compartment_and_released(self):
        tracker = CanSuccess(TARGET)
        tracker.update(state([0.2, 0.4, 0.88], [0.2, 0.4, 0.86]))
        self.assertFalse(tracker.succeeded)  # gripper still at the can
        tracker.update(state([0.2, 0.4, 0.95], [0.35, 0.4, 0.86]))
        self.assertFalse(tracker.succeeded)  # outside the compartment
        tracker.update(state([0.2, 0.4, 0.86 + 1.01 * RELEASE_DISTANCE_M], [0.2, 0.4, 0.86]))
        self.assertTrue(tracker.succeeded)
        tracker.update(state([0.2, 0.4, 0.88], [0.0, 0.0, 0.86]))
        self.assertTrue(tracker.succeeded)  # latches


class TestCanEnv(unittest.TestCase):
    def test_scripted_policy_succeeds_and_matches_robosuite_success(self):
        spec = get_spec("pick_place_can")
        self.assertIs(spec.make_env, CanEnv)
        env = spec.make_env(seed=1)
        self.addCleanup(env.close)
        current, goal = env.reset()
        np.testing.assert_allclose(goal[:2], [0.1975, 0.4025])
        self.assertEqual(current.as_array().shape, (11,))
        self.assertEqual(env.action_spec[0].shape, (4,))
        policy = ScriptedCanPolicy(goal)
        tracker = env.success_tracker(goal)
        for _ in range(env.episode_steps):
            current = env.step(policy(current))
            tracker.update(current)
            self.assertEqual(tracker.succeeded, env._env._check_success())
            if tracker.succeeded:
                break
        self.assertTrue(tracker.succeeded)
        self.assertLess(env.goal_distance(current, goal), 0.05)


class TestAnalyticalCanModel(unittest.TestCase):
    def setUp(self):
        self.model = AnalyticalCanModel(GOAL)

    def score(self, current, actions):
        return self.model.score_sequences(current, np.array(actions, dtype=float))

    def test_unplaced_cost_applies_until_gripper_is_clear_of_the_can(self):
        hold = [[[0.0, 0.0, 0.0, -1.0]] * 3]
        placed = self.score(state([0.2, 0.4, 0.95], GOAL), hold)
        too_close = self.score(state([0.2, 0.4, 0.88], GOAL), hold)
        self.assertAlmostEqual(too_close[0] - placed[0], 3 * 0.01)

    def test_releasing_away_from_goal_is_penalized(self):
        held = state([0.1, -0.2, 1.0], [0.1, -0.2, 1.0], opening=0.05, grasped=True)
        keep, release = self.score(held, [[[0.0, 0.0, 0.0, 1.0]] * 10, [[0.0, 0.0, 0.0, -1.0]] * 10])
        self.assertLess(keep, release)

    def test_descending_beside_the_can_costs_more_than_from_above(self):
        can = [0.1, -0.2, 0.86]
        from_above = self.score(state([0.1, -0.2, 0.96], can), [[[0.0, 0.0, -1.0, -1.0]] * 6])
        beside = self.score(state([0.1, -0.15, 0.96], can), [[[0.0, -0.3, -1.0, -1.0]] * 6])
        self.assertLess(from_above[0], beside[0])

    def test_releasing_over_the_goal_beats_holding_on(self):
        held = state([0.2, 0.4, 0.88], [0.2, 0.4, 0.88], opening=0.05, grasped=True)
        release, keep = self.score(held, [[[0.0, 0.0, 0.5, -1.0]] * 12, [[0.0, 0.0, 0.5, 1.0]] * 12])
        self.assertLess(release, keep)


if __name__ == "__main__":
    unittest.main()
