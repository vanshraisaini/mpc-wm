"""! MPPI as a policy for envs.rollout.run_episode."""

from collections.abc import Callable
from typing import Any

import numpy as np

from envs.base import Policy
from mpc_baseline.models.base import MPCSetup
from mpc_baseline.planners.mppi import MPPI, MPPIConfig


def mppi_policy(
    setup: MPCSetup,
    *,
    planner_seed: int,
    config: MPPIConfig | None = None,
    model_kwargs: dict[str, Any] | None = None,
) -> Callable[[np.ndarray], Policy]:
    """! Fresh MPPI planner and cost model per episode, seeded with planner_seed.

    config and model_kwargs replace the setup's values when given.
    """
    config = setup.mppi if config is None else config
    model_kwargs = setup.model_kwargs if model_kwargs is None else model_kwargs

    def make(goal: np.ndarray) -> Policy:
        score_sequences = setup.make_model(goal, **model_kwargs).score_sequences
        planner = MPPI(config, seed=planner_seed)
        return lambda state: planner.plan(state, score_sequences)

    return make
