from collections.abc import Callable
from typing import TypeVar

import numpy as np


State = TypeVar("State")


class MPPI:
    """! Receding-horizon MPPI for normalized xyz and binary gripper actions."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        num_samples: int = 1024,
        horizon: int = 24,
        temperature: float = 0.02,
        xyz_noise: float = 0.45,
        gripper_noise: float = 1.25,
        correlation: float = 0.85,
    ):
        """! Configure the sample count, horizon, temperature, and normalized action noise."""
        if num_samples < 1 or horizon < 1 or temperature <= 0.0:
            raise ValueError("Sample count, horizon, and temperature must be positive.")
        if xyz_noise < 0.0 or gripper_noise < 0.0 or not 0.0 <= correlation < 1.0:
            raise ValueError("Noise scales must be nonnegative and correlation in [0, 1).")

        self._rng = np.random.default_rng(seed)
        self._num_samples = num_samples
        self._temperature = temperature
        self._noise_scale = np.array([xyz_noise, xyz_noise, xyz_noise, gripper_noise])
        self._correlation = correlation
        self._innovation_scale = np.sqrt(1.0 - correlation**2)
        self._nominal = np.empty((horizon, 4))
        self.reset()

    def reset(self) -> None:
        """! Restore a stationary, open warm start and retain the RNG stream."""
        self._nominal[:, :3] = 0.0
        self._nominal[:, 3] = -1.0

    def plan(
        self,
        state: State,
        score_sequences: Callable[[State, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """! Score (K, H, 4) sequences and return the weighted first action (4,)."""
        horizon = len(self._nominal)
        noise = self._rng.standard_normal((horizon, self._num_samples, 4))
        for step in range(1, horizon):
            noise[step] = self._correlation * noise[step - 1] + self._innovation_scale * noise[step]

        noise[:, 0] = 0.0
        candidates = self._nominal[:, None, :] + noise * self._noise_scale
        np.clip(candidates[..., :3], -1.0, 1.0, out=candidates[..., :3])
        candidates[..., 3] = np.where(candidates[..., 3] > 0.0, 1.0, -1.0)

        costs = score_sequences(state, candidates.swapaxes(0, 1))
        weights = np.exp((costs.min() - costs) / self._temperature)
        weights /= weights.sum()
        plan = np.einsum("k,hki->hi", weights, candidates)
        np.clip(plan[:, :3], -1.0, 1.0, out=plan[:, :3])
        plan[:, 3] = np.where(plan[:, 3] > 0.0, 1.0, -1.0)

        self._nominal[:-1] = plan[1:]
        self._nominal[-1, :3] = 0.0
        self._nominal[-1, 3] = plan[-1, 3]
        return plan[0]
