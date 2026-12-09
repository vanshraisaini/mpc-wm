import tempfile
import unittest
from pathlib import Path

import numpy as np

from envs.panda_lift import LiftState
from mpc_baseline.models import get_mpc_setup
from world_model.data import OffsetGraspPolicy, collect_episode
from world_model.state_model import (
    LearnedLiftModel,
    StateDynamicsEnsemble,
    StateDynamicsMLP,
    learned_setup,
    transitions_from_episodes,
)


class TestStateDynamics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = [
            collect_episode(seed, policy, cameras=())
            for seed, policy in [(1, "scripted"), (2, "random"), (3, "offset_grasp")]
        ]
        x, y = transitions_from_episodes(cls.episodes)
        cls.model = StateDynamicsMLP.fit(x, y, hidden=(32, 32), max_iter=30)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "model.npz"
        cls.model.save(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_state_only_episodes_have_no_images(self):
        ep = self.episodes[0]
        self.assertEqual(ep.images, {})
        self.assertIsNone(ep.proprio)
        self.assertEqual(ep.goal_images, {})
        self.assertEqual(ep.state.shape, (201, 11))

    def test_transitions_pair_each_state_with_its_successor(self):
        x, y = transitions_from_episodes(self.episodes[:1])
        ep = self.episodes[0]
        self.assertEqual(x.shape, (200, 15))
        self.assertEqual(y.shape, (200, 8))
        np.testing.assert_allclose(x[:, 3:6], ep.state[:-1, 3:6] - ep.state[:-1, 0:3])
        np.testing.assert_allclose(x[:, 11:], ep.action)
        np.testing.assert_allclose(y[:, 0:3], ep.state[1:, 0:3] - ep.state[:-1, 0:3])
        np.testing.assert_allclose(y[:, 7], ep.state[1:, 7])

    def test_saved_model_reproduces_predictions(self):
        loaded = StateDynamicsMLP.load(self.path)
        x, _ = transitions_from_episodes(self.episodes[:1])
        np.testing.assert_allclose(loaded.predict(x), self.model.predict(x), rtol=1e-5, atol=1e-6)
        self.assertEqual(loaded.metadata["hidden"], [32, 32])

    def test_learned_cost_model_scores_sequences(self):
        s = self.episodes[0].state[0]
        state = LiftState(s[0:3], s[3:6], s[6], bool(s[7]), s[8:11])
        model = LearnedLiftModel(self.episodes[0].goal, model_path=self.path)
        actions = np.random.default_rng(0).uniform(-1, 1, (64, 14, 4))
        actions[..., 3] = np.sign(actions[..., 3])
        costs = model.score_sequences(state, actions)
        self.assertEqual(costs.shape, (64,))
        self.assertTrue(np.all(np.isfinite(costs)) and np.all(costs >= 0))

    def test_learned_setup_shares_the_baseline_mppi_settings(self):
        setup = get_mpc_setup("panda_lift", self.path)
        self.assertEqual(setup.mppi, get_mpc_setup("panda_lift").mppi)
        self.assertEqual(setup.model_kwargs["model_path"], str(self.path))
        with self.assertRaises(ValueError):
            learned_setup("pick_place_can", self.path)


class TestEnsemble(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        episodes = [collect_episode(s, p, cameras=()) for s, p in [(4, "scripted"), (5, "offset_grasp")]]
        x, y = transitions_from_episodes(episodes)
        cls.x = x
        cls.members = [StateDynamicsMLP.fit(x, y, hidden=(16, 16), max_iter=20, seed=s) for s in (0, 1)]
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.single_path, cls.ensemble_path = root / "single.npz", root / "ensemble.npz"
        cls.members[0].save(cls.single_path)
        StateDynamicsEnsemble(cls.members).save(cls.ensemble_path)
        s0 = episodes[0].state[0]
        cls.state = LiftState(s0[0:3], s0[3:6], s0[6], bool(s0[7]), s0[8:11])
        cls.goal = episodes[0].goal
        cls.actions = np.random.default_rng(1).uniform(-1, 1, (32, 14, 4))
        cls.actions[..., 3] = np.sign(cls.actions[..., 3])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_members_predict_like_the_individual_models(self):
        ensemble = StateDynamicsEnsemble.load(self.ensemble_path)
        self.assertEqual(len(ensemble), 2)
        batched = ensemble.predict(np.stack([self.x[:50], self.x[:50]]))
        for j, member in enumerate(self.members):
            np.testing.assert_allclose(batched[j], member.predict(self.x[:50]), rtol=1e-4, atol=1e-5)

    def test_single_model_file_loads_as_an_ensemble_of_one(self):
        self.assertEqual(len(StateDynamicsEnsemble.load(self.single_path)), 1)

    def test_disagreement_penalty_adds_cost_only_for_an_ensemble(self):
        def costs(path, weight):
            model = LearnedLiftModel(self.goal, model_path=path, uncertainty_weight=weight)
            return model.score_sequences(self.state, self.actions)

        np.testing.assert_allclose(costs(self.single_path, 0.0), costs(self.single_path, 50.0))
        plain, penalized = costs(self.ensemble_path, 0.0), costs(self.ensemble_path, 50.0)
        self.assertTrue(np.all(penalized >= plain))
        self.assertTrue(np.any(penalized > plain))

    def test_setup_passes_the_uncertainty_weight(self):
        setup = get_mpc_setup("panda_lift", self.ensemble_path, 3.0)
        self.assertEqual(setup.model_kwargs["uncertainty_weight"], 3.0)


try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "multi-step training needs PyTorch")
class TestMultiStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from world_model.multistep import fit_multistep

        cls.episodes = [
            collect_episode(seed, policy, cameras=())
            for seed, policy in [(11, "scripted"), (12, "offset_grasp"), (13, "random")]
        ]
        cls.model = fit_multistep(
            cls.episodes[:2], cls.episodes[2:], hidden=(16, 16), horizon=5, epochs=4,
            warmup=2, stride=10, verbose=False,
        )

    def test_returns_a_numpy_model_with_the_usual_layout(self):
        self.assertEqual([w.shape for w in self.model.weights], [(15, 16), (16, 16), (16, 8)])
        self.assertEqual(self.model.metadata["trainer"], "torch_multistep")
        x, _ = transitions_from_episodes(self.episodes[:1])
        self.assertTrue(np.all(np.isfinite(self.model.predict(x))))

    def test_numpy_prediction_matches_the_torch_network(self):
        import torch
        from torch import nn

        layers = []
        for i, (w, b) in enumerate(zip(self.model.weights, self.model.biases)):
            linear = nn.Linear(*w.shape)
            linear.weight.data = torch.tensor(w.T)
            linear.bias.data = torch.tensor(b)
            layers += [linear] + ([nn.ReLU()] if i < len(self.model.weights) - 1 else [])
        net = nn.Sequential(*layers)
        x, _ = transitions_from_episodes(self.episodes[:1])
        with torch.no_grad():
            out = net(torch.tensor((x - self.model.x_mean) / self.model.x_std, dtype=torch.float32))
        expected = out.numpy() * self.model.y_std + self.model.y_mean
        np.testing.assert_allclose(self.model.predict(x), expected, rtol=1e-4, atol=1e-5)

    def test_saved_model_plans_through_the_usual_cost_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ms.npz"
            self.model.save(path)
            s = self.episodes[0].state[0]
            state = LiftState(s[0:3], s[3:6], s[6], bool(s[7]), s[8:11])
            actions = np.sign(np.random.default_rng(2).uniform(-1, 1, (16, 14, 4)))
            costs = LearnedLiftModel(self.episodes[0].goal, model_path=path).score_sequences(state, actions)
        self.assertEqual(costs.shape, (16,))
        self.assertTrue(np.all(np.isfinite(costs)))


class TestOffsetGrasp(unittest.TestCase):
    def test_offsets_are_reproducible_and_bounded(self):
        a = OffsetGraspPolicy(np.zeros(3), np.random.default_rng(5), noise=0.0)
        b = OffsetGraspPolicy(np.zeros(3), np.random.default_rng(5), noise=0.0)
        np.testing.assert_array_equal(a._offset, b._offset)
        self.assertTrue(np.all(np.abs(a._offset[:2]) <= 0.025))
        self.assertTrue(-0.01 <= a._offset[2] <= 0.05)


if __name__ == "__main__":
    unittest.main()
