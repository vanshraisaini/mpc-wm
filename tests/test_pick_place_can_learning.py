import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import timm  # noqa: F401
    import torch  # noqa: F401
    HAVE_DINO_DEPS = True
except ImportError:
    HAVE_DINO_DEPS = False

from envs.pick_place_can import CONDITIONS, CanEnv
from mpc_baseline.models import get_mpc_setup
from world_model.data import OffsetCanPolicy, collect_episode, read_episodes, write_episodes
from world_model.state_model import (
    LearnedCanModel,
    LearnedGraspRollout,
    StateDynamicsEnsemble,
    StateDynamicsMLP,
    learned_setup,
    transitions_from_episodes,
)

CAMERAS = ("agentview", "robot0_eye_in_hand")


class TestCanObservations(unittest.TestCase):
    def test_images_and_proprio_only_when_cameras_are_requested(self):
        env = CanEnv(3, image_cameras=CAMERAS)
        self.addCleanup(env.close)
        state, _ = env.reset()
        self.assertEqual({c: v.shape for c, v in state.images.items()}, {c: (84, 84, 3) for c in CAMERAS})
        self.assertEqual(state.proprio.shape, (9,))
        np.testing.assert_array_equal(state.obj_pos, state.can_pos)
        plain = CanEnv(3)
        self.addCleanup(plain.close)
        self.assertIsNone(plain.reset()[0].images)

    def test_conditions_scale_the_can_mass_and_friction(self):
        self.assertEqual([c.name for c in CONDITIONS][0], "nominal")
        self.assertEqual(len(CONDITIONS), 6)
        nominal, heavy = CanEnv(4), CanEnv(4, can_mass_scale=4.0, can_friction_scale=2.0)
        self.addCleanup(nominal.close)
        self.addCleanup(heavy.close)
        nominal.reset()
        heavy.reset()
        model_n, model_h = nominal._env.sim.model._model, heavy._env.sim.model._model
        body = nominal._can_body_id
        self.assertAlmostEqual(model_h.body_mass[body], 4.0 * model_n.body_mass[body])
        np.testing.assert_allclose(
            model_h.geom_friction[heavy._can_geom_ids], 2.0 * model_n.geom_friction[nominal._can_geom_ids]
        )


class TestCanGoalAndData(unittest.TestCase):
    def test_goal_observation_is_the_released_can_in_its_compartment(self):
        from envs.pick_place_can.goal import goal_state_at

        env = CanEnv(0)
        _, goal = env.reset()
        env.close()
        state = goal_state_at(goal, image_cameras=CAMERAS)
        self.assertFalse(state.grasped)
        self.assertLess(np.linalg.norm(state.can_pos[:2] - goal[:2]), 0.06)
        self.assertEqual(state.images["agentview"].shape, (84, 84, 3))

    def test_state_only_episodes_round_trip_with_the_env_name(self):
        episodes = [collect_episode(seed, policy, env_name="pick_place_can", cameras=())
                    for seed, policy in [(31, "scripted"), (32, "random")]]
        self.assertEqual(episodes[0].state.shape, (401, 11))
        self.assertEqual(episodes[0].action.shape, (400, 4))
        self.assertTrue(episodes[0].success)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "can.h5"
            write_episodes(path, episodes, cameras=(), image_size=84, noise=0.3, env_name="pick_place_can")
            import h5py

            with h5py.File(path, "r") as f:
                self.assertEqual(f.attrs["env"], "pick_place_can")
            back = read_episodes(path)
        np.testing.assert_array_equal(back[1].state, episodes[1].state)

    def test_offset_grasp_policy_is_reproducible(self):
        env = CanEnv(5)
        self.addCleanup(env.close)
        state, goal = env.reset()
        a = OffsetCanPolicy(goal, np.random.default_rng(1), 0.3)
        b = OffsetCanPolicy(goal, np.random.default_rng(1), 0.3)
        np.testing.assert_array_equal(a(state), b(state))
        self.assertTrue(np.all(np.abs(a._offset) <= 0.04))


class TestLearnedCanModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        episodes = [collect_episode(seed, policy, env_name="pick_place_can", cameras=())
                    for seed, policy in [(41, "scripted"), (42, "offset_grasp")]]
        x, y = transitions_from_episodes(episodes)
        cls.members = [StateDynamicsMLP.fit(x, y, hidden=(16, 16), max_iter=20, seed=s) for s in (0, 1)]
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.single, cls.ensemble = root / "single.npz", root / "ensemble.npz"
        cls.members[0].save(cls.single)
        StateDynamicsEnsemble(cls.members).save(cls.ensemble)
        env = CanEnv(1003)
        cls.state, cls.goal = env.reset()
        env.close()
        cls.actions = np.sign(np.random.default_rng(2).uniform(-1, 1, (6, 5, 4)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_setup_shares_the_can_baseline_mppi_and_cost_settings(self):
        setup = learned_setup("pick_place_can", self.single)
        base = get_mpc_setup("pick_place_can")
        self.assertIs(setup.make_model, LearnedCanModel)
        self.assertEqual(setup.mppi, base.mppi)
        self.assertEqual(get_mpc_setup("pick_place_can", self.single).mppi, base.mppi)

    def test_single_model_scores_the_baseline_cost_on_its_own_rollout(self):
        model = LearnedCanModel(self.goal, model_path=self.single, uncertainty_weight=0.0)
        costs = model.score_sequences(self.state, self.actions)
        self.assertEqual(costs.shape, (6,))
        self.assertTrue(np.all(np.isfinite(costs)))
        rollout = LearnedGraspRollout(
            StateDynamicsEnsemble([self.members[0]]), 6, ee_pos=self.state.ee_pos, obj_pos=self.state.can_pos,
            ee_vel=self.state.ee_vel, opening=self.state.gripper_opening, grasped=self.state.grasped,
        )
        np.testing.assert_allclose(costs, model.score_rollout(rollout, self.actions), rtol=1e-6)

    def test_disagreement_penalty_applies_only_to_an_ensemble(self):
        plain = LearnedCanModel(self.goal, model_path=self.ensemble, uncertainty_weight=0.0)
        penalized = LearnedCanModel(self.goal, model_path=self.ensemble, uncertainty_weight=100.0)
        base = plain.score_sequences(self.state, self.actions)
        self.assertTrue(np.all(penalized.score_sequences(self.state, self.actions) > base))
        single = LearnedCanModel(self.goal, model_path=self.single, uncertainty_weight=100.0)
        unpenalized = LearnedCanModel(self.goal, model_path=self.single, uncertainty_weight=0.0)
        np.testing.assert_allclose(
            single.score_sequences(self.state, self.actions), unpenalized.score_sequences(self.state, self.actions)
        )


@unittest.skipUnless(HAVE_DINO_DEPS, "the DINOv2 state planner needs torch and timm")
class TestCanDinoState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from world_model.dino_state import fit_readout
        from world_model.dino_features import get_encoder

        encoder = get_encoder(56, 2, pretrained=False, device="cpu")
        ep = collect_episode(51, "scripted", env_name="pick_place_can", cameras=CAMERAS, goal_images=False)
        train = [{"feat": {c: encoder.encode(ep.images[c]) for c in CAMERAS}, "proprio": ep.proprio,
                  "state": ep.state}]
        cls.readout = fit_readout(train, cameras=CAMERAS, pca_dim=8, size=56, grid=2, pretrained=False)
        x, y = transitions_from_episodes([ep])
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.dynamics = root / "dyn.npz"
        StateDynamicsMLP.fit(x, y, hidden=(16, 16), max_iter=20).save(cls.dynamics)
        cls.readout.metadata.update(dynamics_path=str(cls.dynamics), env="pick_place_can")
        cls.path = root / "dino_state"
        cls.readout.save(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_setup_routes_to_the_can_planner_and_refuses_the_other_env(self):
        setup = get_mpc_setup("pick_place_can", self.path)
        self.assertEqual(setup.env_kwargs, {"image_cameras": CAMERAS})
        self.assertEqual(setup.model_kwargs["env_name"], "pick_place_can")
        self.assertEqual(setup.mppi, get_mpc_setup("pick_place_can").mppi)
        with self.assertRaises(ValueError):
            get_mpc_setup("panda_lift", self.path)

    def test_planner_estimates_the_can_and_scores_sequences(self):
        from world_model.dino_state import DinoStateModel

        env = CanEnv(1004, image_cameras=CAMERAS)
        self.addCleanup(env.close)
        state, goal = env.reset()
        model = DinoStateModel(goal, model_path=self.path, dynamics_path=self.dynamics, env_name="pick_place_can",
                               uncertainty_weight=0.0)
        est = model.estimated_state(state)
        np.testing.assert_array_equal(est.ee_pos, state.ee_pos)
        self.assertIsNone(est.images)
        self.assertEqual(model.goal.shape, (3,))
        costs = model.score_sequences(state, np.sign(np.random.default_rng(3).uniform(-1, 1, (4, 5, 4))))
        self.assertEqual(costs.shape, (4,))


if __name__ == "__main__":
    unittest.main()
