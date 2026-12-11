import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import timm  # noqa: F401
    import torch  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

from mpc_baseline.models import get_mpc_setup

CAMERAS = ("agentview", "robot0_eye_in_hand")


@unittest.skipUnless(HAVE_DEPS, "the DINOv2 state planner needs torch and timm")
class TestDinoStatePlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from world_model.data import collect_episode
        from world_model.dino_state import fit_readout
        from world_model.dino_features import get_encoder
        from world_model.state_model import StateDynamicsMLP, transitions_from_episodes

        cls.encoder = get_encoder(56, 2, pretrained=False, device="cpu")
        episodes = [collect_episode(s, p, cameras=CAMERAS, image_size=84, goal_images=False)
                    for s, p in [(21, "scripted"), (22, "offset_grasp")]]
        train = [{
            "feat": {c: cls.encoder.encode(ep.images[c]) for c in CAMERAS},
            "proprio": ep.proprio, "state": ep.state,
        } for ep in episodes]
        cls.readout = fit_readout(train, cameras=CAMERAS, pca_dim=8, size=56, grid=2, pretrained=False)
        x, y = transitions_from_episodes(episodes)
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.dynamics = root / "dyn.npz"
        StateDynamicsMLP.fit(x, y, hidden=(16, 16), max_iter=20).save(cls.dynamics)
        cls.readout.metadata["dynamics_path"] = str(cls.dynamics)
        cls.path = root / "dino_state"
        cls.readout.save(cls.path)
        cls.episodes, cls.train = episodes, train

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_readout_round_trips_and_predicts_offset_and_grasp(self):
        from world_model.dino_state import CubeReadout

        loaded = CubeReadout.load(self.path)
        ep = self.train[0]
        out = loaded.predict(ep["feat"], ep["proprio"])
        self.assertEqual(out.shape, (len(ep["proprio"]), 4))
        np.testing.assert_allclose(out, self.readout.predict(ep["feat"], ep["proprio"]), rtol=1e-4, atol=1e-5)
        self.assertEqual(loaded.metadata["dynamics_path"], str(self.dynamics))

    def test_setup_routes_to_the_dino_state_planner(self):
        setup = get_mpc_setup("panda_lift", self.path)
        self.assertEqual(setup.env_kwargs, {"image_cameras": CAMERAS})
        self.assertEqual(setup.model_kwargs["dynamics_path"], str(self.dynamics))
        self.assertEqual(setup.mppi, get_mpc_setup("panda_lift").mppi)

    def test_planner_replaces_only_the_privileged_fields(self):
        from envs.panda_lift import LiftEnv
        from world_model.dino_state import DinoStateLiftModel

        env = LiftEnv(1004, image_cameras=CAMERAS)
        self.addCleanup(env.close)
        state, goal = env.reset()
        model = DinoStateLiftModel(goal, model_path=self.path, dynamics_path=self.dynamics, uncertainty_weight=0.0)
        est = model.estimated_state(state)
        np.testing.assert_array_equal(est.ee_pos, state.ee_pos)
        np.testing.assert_array_equal(est.ee_vel, state.ee_vel)
        self.assertEqual(est.gripper_opening, state.gripper_opening)
        self.assertEqual(model.goal.shape, (3,))
        actions = np.sign(np.random.default_rng(6).uniform(-1, 1, (8, 5, 4)))
        costs = model.score_sequences(state, actions)
        self.assertEqual(costs.shape, (8,))
        self.assertTrue(np.all(np.isfinite(costs)))


if __name__ == "__main__":
    unittest.main()
