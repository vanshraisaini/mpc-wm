import unittest

import numpy as np

from envs import get_spec
from envs.panda_lift import CONDITIONS, LiftEnv, LiftState, LiftSuccess


def at_height(height, grasped=True):
    return LiftState(np.zeros(3), np.array([0.0, 0.0, height]), 0.059, grasped)


class TestLiftSuccess(unittest.TestCase):
    def test_height_tolerance_is_inclusive_and_success_latches(self):
        goal_height = 0.9
        tracker = LiftSuccess(goal_height)
        for _ in range(9):
            tracker.update(at_height(goal_height - 0.02))
        self.assertFalse(tracker.succeeded)
        tracker.update(at_height(goal_height + 0.02))
        self.assertTrue(tracker.succeeded)
        tracker.update(at_height(goal_height, grasped=False))
        self.assertTrue(tracker.succeeded)

    def test_interruption_restarts_consecutive_steps(self):
        goal_height = 0.9
        interruptions = [
            (goal_height, False),
            (np.nextafter(goal_height - 0.02, -np.inf), True),
            (np.nextafter(goal_height + 0.02, np.inf), True),
        ]
        for height, grasped in interruptions:
            with self.subTest(height=height, grasped=grasped):
                tracker = LiftSuccess(goal_height)
                for _ in range(9):
                    tracker.update(at_height(goal_height))
                tracker.update(at_height(height, grasped))
                for _ in range(9):
                    tracker.update(at_height(goal_height))
                self.assertFalse(tracker.succeeded)
                tracker.update(at_height(goal_height))
                self.assertTrue(tracker.succeeded)


class TestLiftEnv(unittest.TestCase):
    def test_condition_resets_pair_state_and_do_not_compound_cube_scaling(self):
        nominal = LiftEnv(seed=1000)
        self.addCleanup(nominal.close)
        nominal_state, nominal_goal = nominal.reset()
        nominal_sim = nominal._env.sim
        nominal_model = nominal_sim.model._model
        body = nominal._env.cube_body_id
        geom = nominal_model.geom(nominal._env.cube.contact_geoms[0]).id

        for condition in CONDITIONS:
            with self.subTest(condition=condition.name):
                mass_scale = condition.env_kwargs.get("cube_mass_scale", 1.0)
                friction_scale = condition.env_kwargs.get("cube_friction_scale", 1.0)
                env = LiftEnv(1000, **condition.env_kwargs)
                try:
                    state, goal = env.reset()
                    np.testing.assert_array_equal(goal, nominal_goal)
                    np.testing.assert_array_equal(state.ee_pos, nominal_state.ee_pos)
                    np.testing.assert_array_equal(state.cube_pos, nominal_state.cube_pos)
                    self.assertEqual(state.gripper_opening, nominal_state.gripper_opening)
                    self.assertEqual(state.grasped, nominal_state.grasped)
                    sim = env._env.sim
                    for field in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
                        np.testing.assert_array_equal(
                            getattr(sim.data._data, field), getattr(nominal_sim.data._data, field)
                        )

                    model = sim.model._model
                    for reset_index in range(3):
                        if reset_index > 0:
                            env.reset()
                        self.assertEqual(
                            model.body_mass[body], nominal_model.body_mass[body] * mass_scale
                        )
                        np.testing.assert_array_equal(
                            model.body_inertia[body],
                            nominal_model.body_inertia[body] * mass_scale,
                        )
                        np.testing.assert_array_equal(
                            model.geom_friction[geom],
                            nominal_model.geom_friction[geom] * friction_scale,
                        )
                finally:
                    env.close()

    def test_translation_scale_and_fixed_orientation(self):
        env = LiftEnv(seed=0)
        self.addCleanup(env.close)
        state, goal = env.reset()
        arm = env._env.robots[0].part_controllers["right"]
        reset_orientation = arm.ref_ori_mat.copy()

        np.testing.assert_array_equal(env.action_spec, [[-1.0] * 4, [1.0] * 4])
        np.testing.assert_array_equal(goal[:2], state.cube_pos[:2])
        self.assertAlmostEqual(goal[2], env._env.table_offset[2] + 0.1)
        self.assertLess(reset_orientation[2, 2], -0.98)

        np.testing.assert_array_equal(state.ee_vel, np.zeros(3))
        next_state = env.step(np.array([1.0, 0.5, -1.0, -1.0]))
        np.testing.assert_allclose(arm.goal_pos, state.ee_pos + [0.05, 0.025, -0.05])
        np.testing.assert_allclose(next_state.ee_vel, next_state.ee_pos - state.ee_pos)
        arm.set_goal(np.zeros(3))
        np.testing.assert_allclose(arm.goal_pos, arm.ref_pos)
        np.testing.assert_allclose(arm.goal_ori, reset_orientation, atol=1e-12, rtol=0)

    def test_registered_spec_and_state_vector(self):
        spec = get_spec("panda_lift")
        self.assertIs(spec.make_env, LiftEnv)
        env = spec.make_env(seed=0)
        self.addCleanup(env.close)
        state, goal = env.reset()
        self.assertEqual(env.action_spec[0].shape, (4,))
        vector = state.as_array()
        self.assertEqual(vector.shape, (11,))
        np.testing.assert_array_equal(vector[3:6], state.cube_pos)
        self.assertEqual(env.goal_distance(state, goal), np.linalg.norm(state.cube_pos - goal))


if __name__ == "__main__":
    unittest.main()
