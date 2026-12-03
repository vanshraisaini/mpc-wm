from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np


State = TypeVar("State")


@dataclass(frozen=True)
class MPPIConfig:
    """! Planner settings for normalized actions in [-1, 1].

    noise_scale has one entry per action dimension. Dimensions in binary_dims are
    snapped to -1 or +1 (for example a gripper) and keep their value at the end of the
    shifted warm start; the others are clipped to [-1, 1] and decay to zero. rest_action
    is the warm start after reset.
    """

    noise_scale: tuple[float, ...]
    rest_action: tuple[float, ...]
    binary_dims: tuple[int, ...] = ()
    num_samples: int = 1024
    horizon: int = 14
    temperature: float = 0.003
    correlation: float = 0.85

    def __post_init__(self):
        if self.num_samples < 1 or self.horizon < 1 or self.temperature <= 0.0:
            raise ValueError("Sample count, horizon, and temperature must be positive.")
        if min(self.noise_scale) < 0.0 or not 0.0 <= self.correlation < 1.0:
            raise ValueError("Noise scales must be nonnegative and correlation in [0, 1).")
        if len(self.rest_action) != len(self.noise_scale):
            raise ValueError("rest_action and noise_scale need one entry per action dimension.")
        if any(not 0 <= dim < len(self.noise_scale) for dim in self.binary_dims):
            raise ValueError("binary_dims must index action dimensions.")

    @property
    def action_dim(self) -> int:
        return len(self.noise_scale)


class MPPI:
    """! Receding-horizon MPPI with temporally correlated sampling and a shifted warm start."""

    def __init__(self, config: MPPIConfig, *, seed: int | None = None):
        self._rng = np.random.default_rng(seed)
        self._config = config
        self._noise_scale = np.array(config.noise_scale, dtype=float)
        self._innovation_scale = np.sqrt(1.0 - config.correlation**2)
        self._binary = np.zeros(config.action_dim, dtype=bool)
        self._binary[list(config.binary_dims)] = True
        self._continuous = ~self._binary
        self._nominal = np.empty((config.horizon, config.action_dim))
        self.reset()

    def reset(self) -> None:
        """! Restore the rest-action warm start and retain the RNG stream."""
        self._nominal[:] = self._config.rest_action

    def plan(
        self,
        state: State,
        score_sequences: Callable[[State, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """! Score (K, H, action_dim) sequences and return the weighted first action."""
        config = self._config
        noise = self._rng.standard_normal((config.horizon, config.num_samples, config.action_dim))
        for step in range(1, config.horizon):
            noise[step] = config.correlation * noise[step - 1] + self._innovation_scale * noise[step]

        # Keep the unperturbed warm start as one candidate.
        noise[:, 0] = 0.0
        candidates = self._nominal[:, None, :] + noise * self._noise_scale
        self._legalize(candidates)

        costs = score_sequences(state, candidates.swapaxes(0, 1))
        weights = np.exp((costs.min() - costs) / config.temperature)
        weights /= weights.sum()
        plan = np.einsum("k,hki->hi", weights, candidates)
        self._legalize(plan)

        self._nominal[:-1] = plan[1:]
        self._nominal[-1] = np.where(self._binary, plan[-1], 0.0)
        return plan[0]

    def _legalize(self, actions: np.ndarray) -> None:
        """! Clip continuous dimensions to [-1, 1] and snap binary ones to -1 or +1, in place."""
        actions[..., self._continuous] = np.clip(actions[..., self._continuous], -1.0, 1.0)
        actions[..., self._binary] = np.where(actions[..., self._binary] > 0.0, 1.0, -1.0)
