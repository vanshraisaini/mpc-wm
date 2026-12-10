"""! PickPlaceCan benchmark conditions: the same mass and friction changes as Panda Lift."""

from envs.base import Condition

CONDITIONS = (
    Condition("nominal"),
    Condition("mass_0.5x", {"can_mass_scale": 0.5}),
    Condition("mass_2x", {"can_mass_scale": 2.0}),
    Condition("mass_4x", {"can_mass_scale": 4.0}),
    Condition("friction_0.5x", {"can_friction_scale": 0.5}),
    Condition("friction_2x", {"can_friction_scale": 2.0}),
)
