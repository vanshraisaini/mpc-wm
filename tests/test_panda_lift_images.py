import unittest

import numpy as np

from envs.panda_lift import LiftEnv, ScriptedLiftPolicy
from envs.panda_lift.env import IMAGE_SIZE


class TestLiftImageObservations(unittest.TestCase):
    def test_default_env_has_no_images(self):
        env = LiftEnv(0)
        self.addCleanup(env.close)
        state, _ = env.reset()
        self.assertIsNone(state.images)
        self.assertIsNone(state.proprio)

    def test_images_and_proprio_track_the_scene(self):
        cameras = ("agentview", "robot0_eye_in_hand")
        env = LiftEnv(0, image_cameras=cameras)
        self.addCleanup(env.close)
        state, goal = env.reset()
        self.assertEqual(set(state.images), set(cameras))
        for image in state.images.values():
            self.assertEqual(image.shape, (IMAGE_SIZE, IMAGE_SIZE, 3))
            self.assertEqual(image.dtype, np.uint8)
            self.assertGreater(image.std(), 5.0)  # a rendered scene, not a blank frame
        self.assertEqual(state.proprio.shape, (9,))
        np.testing.assert_allclose(state.proprio[:3], state.ee_pos)

        first = state.images["agentview"].astype(int)
        policy = ScriptedLiftPolicy(goal)
        for _ in range(40):
            state = env.step(policy(state))
        moved = np.abs(state.images["agentview"].astype(int) - first).mean()
        self.assertGreater(moved, 0.5)  # the arm moved, so the image changed
        np.testing.assert_allclose(state.proprio[:3], state.ee_pos)

    def test_image_obs_do_not_change_the_dynamics(self):
        plain, with_images = LiftEnv(3), LiftEnv(3, image_cameras=("agentview",))
        self.addCleanup(plain.close)
        self.addCleanup(with_images.close)
        a, goal = plain.reset()
        b, _ = with_images.reset()
        policy_a, policy_b = ScriptedLiftPolicy(goal), ScriptedLiftPolicy(goal)
        for _ in range(30):
            a, b = plain.step(policy_a(a)), with_images.step(policy_b(b))
        np.testing.assert_allclose(a.as_array(), b.as_array())


if __name__ == "__main__":
    unittest.main()
