"""! Environment-agnostic closed-loop episode runner."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, TypeVar

import numpy as np

from envs.base import ControlEnv, Policy

S = TypeVar("S")


@dataclass(frozen=True)
class Transition(Generic[S]):
    """! One control step, as passed to on_step; also the unit of world-model datasets."""

    state: S
    action: np.ndarray
    next_state: S


@dataclass
class EpisodeResult:
    """! Task outcome, final goal distance, and the duration (s) of each policy call."""

    success: bool
    final_distance: float
    policy_times_s: tuple[float, ...] = ()


def run_episode(
    env: ControlEnv,
    make_policy: Callable[[np.ndarray], Policy],
    *,
    on_step: Callable[[Transition], None] | None = None,
) -> EpisodeResult:
    """! Reset env, build a policy for the episode goal, and run env.episode_steps steps.

    Only the policy call is timed. on_step runs after each simulation step, outside the
    timer, and receives the transition.
    """
    state, goal = env.reset()
    policy = make_policy(goal)
    success = env.success_tracker(goal)
    policy_times = []
    for _ in range(env.episode_steps):
        started_at = perf_counter()
        action = policy(state)
        policy_times.append(perf_counter() - started_at)
        next_state = env.step(action)
        success.update(next_state)
        if on_step is not None:
            on_step(Transition(state, action, next_state))
        state = next_state
    return EpisodeResult(success.succeeded, env.goal_distance(state, goal), tuple(policy_times))
