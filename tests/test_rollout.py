import unittest
from unittest.mock import patch

import numpy as np

from envs.panda_lift import LiftState, LiftSuccess
from envs.rollout import Transition, run_episode


class FakeEnv:
    """! Scripted ControlEnv: replays fixed states and advances a fake clock per step."""

    control_freq = 20
    episode_steps = 12
    cameras = ("main",)

    def __init__(self, initial, states, goal, clock):
        self._initial, self._states, self._goal, self._clock = initial, states, goal, clock
        self.actions = []

    def reset(self):
        return self._initial, self._goal

    def step(self, action):
        self.actions.append(action)
        self._clock[0] += 10.0
        return self._states[len(self.actions) - 1]

    def success_tracker(self, goal):
        return LiftSuccess(goal[2])

    def goal_distance(self, state, goal):
        return float(np.linalg.norm(state.cube_pos - goal))


class TestRunEpisode(unittest.TestCase):
    def test_replans_from_each_measurement_and_times_only_policy_calls(self):
        goal = np.array([0.0, 0.0, 0.9])
        initial = LiftState(np.array([0.0, 0.0, 1.0]), goal - [0, 0, 0.08], 0.08, False)
        states = [LiftState(goal.copy(), goal.copy(), 0.04, True) for _ in range(FakeEnv.episode_steps)]
        states[-1] = LiftState(goal.copy(), goal - [0, 0, 0.08], 0.08, False)
        clock = [0.0]
        env = FakeEnv(initial, states, goal, clock)
        action = np.array([0.0, 0.0, 0.0, 1.0])
        received_goals, seen_states, transitions = [], [], []

        def make_policy(episode_goal):
            received_goals.append(episode_goal)

            def policy(state):
                seen_states.append(state)
                clock[0] += 0.125
                return action

            return policy

        def on_step(transition):
            transitions.append(transition)
            clock[0] += 5.0

        with patch("envs.rollout.perf_counter", side_effect=lambda: clock[0]):
            result = run_episode(env, make_policy, on_step=on_step)

        self.assertEqual(len(received_goals), 1)
        self.assertIs(received_goals[0], goal)
        self.assertEqual(seen_states, [initial, *states[:-1]])
        self.assertEqual(len(env.actions), FakeEnv.episode_steps)
        self.assertEqual(
            transitions,
            [Transition(s, action, n) for s, n in zip([initial, *states[:-1]], states)],
        )
        self.assertEqual(result.policy_times_s, (0.125,) * FakeEnv.episode_steps)
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.final_distance, 0.08)


if __name__ == "__main__":
    unittest.main()
