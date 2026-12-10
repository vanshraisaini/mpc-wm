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

from envs.panda_lift.env import HEIGHT_TOLERANCE_M
from envs.panda_lift.goal import goal_state, goal_state_at
from mpc_baseline.models import get_mpc_setup

CAMERAS = ("agentview", "robot0_eye_in_hand")


class TestGoalFromPosition(unittest.TestCase):
    def test_placed_cube_matches_the_seeded_goal(self):
        seeded, goal = goal_state(1001, image_cameras=CAMERAS)
        placed = goal_state_at(goal, image_cameras=CAMERAS)
        self.assertTrue(placed.grasped)
        self.assertLessEqual(abs(placed.cube_pos[2] - goal[2]), HEIGHT_TOLERANCE_M)
        self.assertLess(np.linalg.norm(placed.cube_pos[:2] - goal[:2]), 0.01)
        diff = np.abs(seeded.images["agentview"].astype(int) - placed.images["agentview"].astype(int))
        self.assertLess(diff.mean(), 5.0)


@unittest.skipUnless(HAVE_DEPS, "the latent world model needs torch and timm")
class TestLatentWorldModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from world_model.latent import (
            LatentSpace, LatentWorldModel, fit_latent_dynamics, fit_pca, get_encoder,
        )
        from world_model.state_model import StateDynamicsEnsemble, StateDynamicsMLP

        cls.encoder = get_encoder(56, 2, pretrained=False, device="cpu")
        rng = np.random.default_rng(0)
        feats = rng.normal(size=(200, cls.encoder.dim)).astype(np.float32)
        pca = {c: fit_pca(feats, 4) for c in CAMERAS}
        space = LatentSpace(CAMERAS, pca, size=56, grid=2, pretrained=False,
                            z_scale=np.ones(17), kappa=0.01)
        episodes = []
        for _ in range(4):
            u = rng.uniform(-1, 1, (30, 4)).astype(np.float32)
            z = np.cumsum(np.concatenate([np.zeros((1, 17)), np.repeat(u, 5, axis=1)[:, :17] * 0.1]), axis=0)
            episodes.append((z.astype(np.float32), u))
        cls.episodes = episodes
        dyn = fit_latent_dynamics(episodes[:3], episodes[3:], hidden=(16, 16), horizon=3, epochs=8,
                                  warmup=2, stride=1, verbose=False)
        cost_head = StateDynamicsMLP.fit(episodes[0][0], np.abs(episodes[0][0][:, :1]), hidden=(8,), max_iter=20)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "wm"
        LatentWorldModel(space, StateDynamicsEnsemble([dyn, dyn]), cost_head).save(cls.path)
        cls.space = space

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_encoder_gives_grid_pooled_patch_features(self):
        images = np.random.default_rng(1).integers(0, 255, (3, 84, 84, 3), dtype=np.uint8)
        feats = self.encoder.encode(images)
        self.assertEqual(feats.shape, (3, 2 * 2 * 384))
        np.testing.assert_allclose(feats, self.encoder.encode(images), rtol=1e-4, atol=1e-4)

    def test_latent_space_round_trips_and_projects(self):
        from world_model.latent import LatentSpace

        self.space.save(Path(self.tmp.name) / "space.npz")
        loaded = LatentSpace.load(Path(self.tmp.name) / "space.npz")
        feats = {c: np.ones((2, self.encoder.dim), np.float32) for c in CAMERAS}
        z = loaded.project(feats, np.zeros((2, 9)))
        self.assertEqual(z.shape, (2, 17))
        np.testing.assert_allclose(z, self.space.project(feats, np.zeros((2, 9))))

    def test_guards_keep_z_and_cost_in_the_training_range(self):
        from world_model.latent import LatentSpace, LatentWorldModel

        space = LatentSpace(CAMERAS, self.space.pca, size=56, grid=2, pretrained=False,
                            z_scale=np.ones(17), kappa=0.01, z_low=np.zeros(17), z_high=np.ones(17),
                            cost_range=(0.0, 0.5))
        z = np.full((2, 17), 5.0, np.float32)
        np.testing.assert_allclose(space.clamp(z), 1.1)
        np.testing.assert_allclose(space.clamp(-z), -0.1)
        space.save(Path(self.tmp.name) / "guarded.npz")
        loaded = LatentSpace.load(Path(self.tmp.name) / "guarded.npz")
        np.testing.assert_allclose(loaded.clamp(z), 1.1)
        self.assertEqual(loaded.cost_range, (0.0, 0.5))
        model = LatentWorldModel.load(self.path)
        model.space = loaded
        costs = model.predict_cost(np.random.default_rng(4).normal(0, 50, (3, 6, 17)).astype(np.float32))
        self.assertTrue(np.all((costs >= 0.0) & (costs <= 0.5)))

    def test_dynamics_learn_the_latent_motion(self):
        from world_model.latent import LatentWorldModel

        model = LatentWorldModel.load(self.path)
        z, u = self.episodes[3]
        pred = z[0] + model.dynamics.members[0].predict(np.concatenate([z[0], u[0]])[None])[0]
        self.assertLess(np.linalg.norm(pred - z[1]), np.linalg.norm(z[0] - z[1]) + 0.05)

    def test_setup_uses_the_tuned_weights_and_accepts_overrides(self):
        import argparse

        from mpc_baseline.models import parse_model_kwargs
        from world_model.latent import DEFAULT_COST_WEIGHT, DEFAULT_GOAL_WEIGHT

        setup = get_mpc_setup("panda_lift", self.path)
        self.assertEqual(setup.model_kwargs["goal_weight"], DEFAULT_GOAL_WEIGHT)
        self.assertEqual(setup.model_kwargs["cost_weight"], DEFAULT_COST_WEIGHT)
        overrides = parse_model_kwargs(argparse.ArgumentParser(), ["goal_weight=0.5", "cost_weight=2"])
        self.assertEqual(overrides, {"goal_weight": 0.5, "cost_weight": 2.0})
        tuned = get_mpc_setup("panda_lift", self.path, None, overrides)
        self.assertEqual((tuned.model_kwargs["goal_weight"], tuned.model_kwargs["cost_weight"]), (0.5, 2.0))
        self.assertEqual(tuned.env_kwargs, setup.env_kwargs)

    def test_final_step_goal_distance_changes_the_scores(self):
        from envs.panda_lift import LiftEnv
        from world_model.latent import LatentLiftModel

        env = LiftEnv(1002, image_cameras=CAMERAS)
        self.addCleanup(env.close)
        state, goal = env.reset()
        actions = np.sign(np.random.default_rng(5).uniform(-1, 1, (6, 4, 4)))
        summed = LatentLiftModel(goal, model_path=self.path, cost_weight=0.0).score_sequences(state, actions)
        final = LatentLiftModel(goal, model_path=self.path, cost_weight=0.0, goal_final=1).score_sequences(state, actions)
        self.assertEqual(final.shape, summed.shape)
        self.assertFalse(np.allclose(final, summed))

    def test_state_cost_scores_predicted_z_with_cost_1(self):
        from envs.panda_lift import LiftEnv
        from world_model.latent import LatentLiftModel, ZReadout

        rng = np.random.default_rng(7)
        z = rng.normal(size=(300, 17)).astype(np.float32)
        readout = ZReadout.fit(z, z[:, :3] * 0.01)
        np.testing.assert_allclose(readout.predict(z[:5]), z[:5, :3] * 0.01, atol=1e-3)
        readout.save(self.path / "z_readout.npz")
        self.addCleanup((self.path / "z_readout.npz").unlink)
        env = LiftEnv(1003, image_cameras=CAMERAS)
        self.addCleanup(env.close)
        state, goal = env.reset()
        actions = np.sign(np.random.default_rng(8).uniform(-1, 1, (6, 4, 4)))
        latent = LatentLiftModel(goal, model_path=self.path).score_sequences(state, actions)
        model = LatentLiftModel(goal, model_path=self.path, state_cost=1)
        self.assertEqual(model._goal_pos.shape, (3,))
        scored = model.score_sequences(state, actions)
        self.assertEqual(scored.shape, (6,))
        self.assertTrue(np.all(np.isfinite(scored)))
        self.assertFalse(np.allclose(scored, latent))

    def test_setup_renders_cameras_and_scores_sequences(self):
        from envs.panda_lift import LiftEnv
        from world_model.latent import LatentLiftModel

        setup = get_mpc_setup("panda_lift", self.path)
        self.assertEqual(setup.env_kwargs, {"image_cameras": CAMERAS})
        self.assertEqual(setup.mppi, get_mpc_setup("panda_lift").mppi)
        env = LiftEnv(1001, **setup.env_kwargs)
        self.addCleanup(env.close)
        state, goal = env.reset()
        model = LatentLiftModel(goal, model_path=self.path, uncertainty_weight=1.0)
        actions = np.sign(np.random.default_rng(3).uniform(-1, 1, (8, 5, 4)))
        costs = model.score_sequences(state, actions)
        self.assertEqual(costs.shape, (8,))
        self.assertTrue(np.all(np.isfinite(costs)))


if __name__ == "__main__":
    unittest.main()
