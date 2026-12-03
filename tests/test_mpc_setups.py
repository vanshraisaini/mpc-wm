import unittest

import numpy as np

from envs import env_names, get_spec
from mpc_baseline.models import get_mpc_setup, mpc_env_names


class TestMPCSetups(unittest.TestCase):
    def test_every_setup_matches_a_registered_env_action_space(self):
        for name in mpc_env_names():
            with self.subTest(env=name):
                self.assertIn(name, env_names())
                setup = get_mpc_setup(name)
                env = get_spec(name).make_env(0)
                try:
                    state, goal = env.reset()
                    low, high = env.action_spec
                    self.assertEqual(low.shape, (setup.mppi.action_dim,))
                    np.testing.assert_array_equal(low, -1.0)
                    np.testing.assert_array_equal(high, 1.0)
                    model = setup.make_model(goal, **setup.model_kwargs)
                    actions = np.zeros((3, setup.mppi.horizon, setup.mppi.action_dim))
                    self.assertEqual(model.score_sequences(state, actions).shape, (3,))
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
