from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from mpc_baseline.planners.mppi import MPPIConfig


class CostModel(Protocol):
    """! Score K action sequences of shape (K, H, action_dim) from a state; lower is better."""

    def score_sequences(self, state: Any, actions: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class MPCSetup:
    """! How MPPI plans in one environment.

    make_model(goal, **model_kwargs) builds the cost model for one episode, and mppi
    holds the tuned planner settings, including the environment's action layout.
    env_kwargs go to the environment, for cost models that need, say, camera images.
    """

    make_model: Callable[..., CostModel]
    mppi: MPPIConfig
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    env_kwargs: dict[str, Any] = field(default_factory=dict)
