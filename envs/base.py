"""! Interfaces shared by every environment and by the projects that use them.

An environment is registered once as an EnvSpec. Controllers (mpc_baseline, and later
world models) and the rollout loop only use these interfaces, so adding an environment
needs no changes outside its own package and one registry line.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

import numpy as np


class State(Protocol):
    """! A measured environment state that planners and models read."""

    def as_array(self) -> np.ndarray:
        """! Flat float vector of the state, for learned models and datasets."""


S = TypeVar("S", bound=State)


class SuccessTracker(Protocol[S]):
    """! Accumulate the task's success criterion over one episode."""

    succeeded: bool

    def update(self, state: S) -> None: ...


class ControlEnv(Protocol[S]):
    """! A goal-conditioned control environment with a fixed episode length.

    Actions are normalized to [-1, 1] in every dimension.
    """

    control_freq: int
    episode_steps: int
    cameras: tuple[str, ...]

    @property
    def action_spec(self) -> tuple[np.ndarray, np.ndarray]: ...

    def reset(self) -> tuple[S, np.ndarray]:
        """! Start an episode and return the measured state and the episode goal."""

    def step(self, action: np.ndarray) -> S: ...

    def success_tracker(self, goal: np.ndarray) -> SuccessTracker[S]: ...

    def goal_distance(self, state: S, goal: np.ndarray) -> float:
        """! Task-specific distance to the goal, reported at episode end."""

    def render_frame(self, camera: str) -> np.ndarray:
        """! RGB frame of shape (H, W, 3); the env must be built with offscreen=True."""

    def close(self) -> None: ...


Policy = Callable[[S], np.ndarray]


@dataclass(frozen=True)
class Condition:
    """! A named benchmark condition, applied as keyword arguments to the env factory."""

    name: str
    env_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvSpec:
    """! Everything needed to build and benchmark one environment, independent of the controller.

    make_env(seed, offscreen=..., **condition.env_kwargs) builds the environment.
    make_scripted_policy(goal) optionally builds a hand-written reference policy.
    diagnose(condition, seed) optionally returns JSON-serializable benchmark checks.
    """

    name: str
    make_env: Callable[..., ControlEnv]
    make_scripted_policy: Callable[[np.ndarray], Policy] | None = None
    conditions: tuple[Condition, ...] = (Condition("nominal"),)
    diagnose: Callable[[Condition, int], dict] | None = None
