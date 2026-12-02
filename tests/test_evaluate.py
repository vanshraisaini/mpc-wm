import unittest
from unittest.mock import Mock, patch

import numpy as np

from mpc_baseline.evaluate import evaluate_mppi_episode
from mpc_baseline.lift_env import HORIZON, LiftEnv, LiftState


class TestEvaluateMPPI(unittest.TestCase):
    def test_replans_from_each_measurement_and_times_only_planner_calls(self):
        goal = np.array([0.0, 0.0, 0.9])
        initial = LiftState(np.array([0.0, 0.0, 1.0]), goal - [0, 0, 0.08], 0.08, False)
        states = [LiftState(goal.copy(), goal.copy(), 0.04, True) for _ in range(HORIZON)]
        states[-1] = LiftState(goal.copy(), goal - [0, 0, 0.08], 0.08, False)
        env = Mock(spec=LiftEnv)
        env.reset.return_value = initial, goal
        clock = 0.0
        step_index = 0
        action = np.array([0.0, 0.0, 0.0, 1.0])

        def simulator_step(received_action):
            nonlocal clock, step_index
            self.assertIs(received_action, action)
            clock += 10
            step_index += 1
            return states[step_index - 1]

        env.step.side_effect = simulator_step
        captured_steps = []

        def capture_frame():
            nonlocal clock
            captured_steps.append(step_index)
            clock += 5

        with (
            patch("mpc_baseline.evaluate.AnalyticalLiftModel") as model_type,
            patch("mpc_baseline.evaluate.MPPI") as planner_type,
            patch("mpc_baseline.evaluate.perf_counter", side_effect=lambda: clock),
        ):
            def plan(state, score_sequences):
                nonlocal clock
                self.assertIs(state, initial if step_index == 0 else states[step_index - 1])
                self.assertIs(score_sequences, model_type.return_value.score_sequences)
                clock += 0.125
                return action

            planner_type.return_value.plan.side_effect = plan
            result = evaluate_mppi_episode(env, planner_seed=13, on_step=capture_frame)

        env.reset.assert_called_once_with()
        self.assertEqual(env.step.call_count, HORIZON)
        self.assertEqual(captured_steps, list(range(1, HORIZON + 1)))
        planner_type.assert_called_once()
        self.assertEqual(planner_type.call_args.kwargs["seed"], 13)
        model_type.assert_called_once()
        self.assertIs(model_type.call_args.args[0], goal)
        self.assertEqual(result.planning_times_s, (0.125,) * HORIZON)
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.final_distance_m, 0.08)


if __name__ == "__main__":
    unittest.main()
