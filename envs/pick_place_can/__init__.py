"""! PickPlaceCan: move a can from the left bin into its compartment of the right bin (robosuite)."""

from envs.base import EnvSpec
from envs.pick_place_can.conditions import CONDITIONS
from envs.pick_place_can.env import CanEnv, CanState, CanSuccess, TargetBin
from envs.pick_place_can.scripted import ScriptedCanPolicy

SPEC = EnvSpec(
    name="pick_place_can",
    make_env=CanEnv,
    make_scripted_policy=ScriptedCanPolicy,
    conditions=CONDITIONS,
)

__all__ = ["CONDITIONS", "SPEC", "CanEnv", "CanState", "CanSuccess", "ScriptedCanPolicy", "TargetBin"]
