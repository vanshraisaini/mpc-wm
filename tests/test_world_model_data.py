import tempfile
import unittest
from pathlib import Path

import numpy as np

from envs.panda_lift.env import HEIGHT_TOLERANCE_M, IMAGE_SIZE, LiftState
from envs.panda_lift.goal import goal_state
from world_model.data import (
    check_seeds,
    collect_episode,
    read_episodes,
    state_cost,
    write_episodes,
)

CAMERAS = ("agentview", "robot0_eye_in_hand")


class TestGoalState(unittest.TestCase):
    def test_goal_is_the_grasped_cube_at_the_target_height(self):
        state, goal = goal_state(0, image_cameras=CAMERAS)
        self.assertTrue(state.grasped)
        self.assertLessEqual(abs(state.cube_pos[2] - goal[2]), HEIGHT_TOLERANCE_M)
        self.assertLess(np.linalg.norm(state.cube_pos[:2] - goal[:2]), 0.02)
        for camera in CAMERAS:
            self.assertEqual(state.images[camera].shape, (IMAGE_SIZE, IMAGE_SIZE, 3))
        self.assertEqual(state.proprio.shape, (9,))


class TestCollection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scripted = collect_episode(1, "scripted", cameras=CAMERAS)
        cls.random = collect_episode(2, "random", cameras=("agentview",), goal_images=False)

    def test_shapes_line_up_with_one_more_observation_than_action(self):
        ep = self.scripted
        steps = ep.action.shape[0]
        self.assertEqual(ep.action.shape, (200, 4))
        for camera in CAMERAS:
            self.assertEqual(ep.images[camera].shape, (steps + 1, IMAGE_SIZE, IMAGE_SIZE, 3))
            self.assertEqual(ep.images[camera].dtype, np.uint8)
            self.assertEqual(ep.goal_images[camera].shape, (IMAGE_SIZE, IMAGE_SIZE, 3))
        self.assertEqual(ep.proprio.shape, (steps + 1, 9))
        self.assertEqual(ep.state.shape, (steps + 1, 11))
        self.assertEqual(ep.cost.shape, (steps + 1,))
        np.testing.assert_allclose(ep.proprio[:, :3], ep.state[:, :3])  # eef pos agrees

    def test_cost_label_matches_cost_1_and_falls_as_scripted_lifts(self):
        ep = self.scripted
        self.assertTrue(ep.success)
        for t in (0, 50, 200):
            s = ep.state[t]
            state = LiftState(s[0:3], s[3:6], s[6], bool(s[7]), s[8:11])
            self.assertAlmostEqual(ep.cost[t], state_cost(state, ep.goal))
        self.assertLess(ep.cost[-1], 0.1 * ep.cost[0])

    def test_random_policy_explores_without_goal_images(self):
        ep = self.random
        self.assertFalse(ep.success)
        self.assertEqual(ep.goal_images, {})
        self.assertGreater(ep.action[:, :3].std(), 0.4)  # uniform actions, not a fixed command

    def test_write_and_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.h5"
            write_episodes(path, [self.scripted], cameras=CAMERAS, image_size=IMAGE_SIZE, noise=0.3)
            (loaded,) = read_episodes(path)
        self.assertEqual((loaded.reset_seed, loaded.policy, loaded.success), (1, "scripted", True))
        for camera in CAMERAS:
            np.testing.assert_array_equal(loaded.images[camera], self.scripted.images[camera])
            np.testing.assert_array_equal(loaded.goal_images[camera], self.scripted.goal_images[camera])
        for name in ("proprio", "state", "cost", "action", "goal", "goal_proprio"):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(self.scripted, name))


class TestSeeds(unittest.TestCase):
    def test_held_out_benchmark_seeds_are_refused(self):
        check_seeds(range(0, 1000))
        with self.assertRaises(ValueError):
            check_seeds([999, 1000])
        with self.assertRaises(ValueError):
            collect_episode(1049, "scripted")


if __name__ == "__main__":
    unittest.main()
