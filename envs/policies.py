"""! Controller-free policies available for every environment.

Each builder returns make_policy(goal) -> policy(state) -> action, the form run_episode
expects.
"""

from collections.abc import Callable

import numpy as np

from envs.base import ControlEnv, EnvSpec, Policy

PolicyFactory = Callable[[np.ndarray], Policy]


def random_policy(env: ControlEnv, rng: np.random.Generator) -> PolicyFactory:
    """! Uniform actions in the env's action bounds; rng continues across episodes."""
    low, high = env.action_spec
    return lambda goal: lambda state: rng.uniform(low, high)


def scripted_policy(spec: EnvSpec) -> PolicyFactory:
    """! The environment's hand-written reference policy."""
    if spec.make_scripted_policy is None:
        raise ValueError(f"{spec.name} has no scripted policy")
    return spec.make_scripted_policy
