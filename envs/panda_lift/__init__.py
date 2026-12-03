"""! Panda Lift: grasp a cube and hold it 0.10 m above the table (robosuite, MuJoCo)."""

from envs.base import EnvSpec
from envs.panda_lift.conditions import CONDITIONS, diagnose_contacts
from envs.panda_lift.env import LiftEnv, LiftState, LiftSuccess
from envs.panda_lift.scripted import ScriptedLiftPolicy

SPEC = EnvSpec(
    name="panda_lift",
    make_env=LiftEnv,
    make_scripted_policy=ScriptedLiftPolicy,
    conditions=CONDITIONS,
    diagnose=diagnose_contacts,
)

__all__ = ["CONDITIONS", "SPEC", "LiftEnv", "LiftState", "LiftSuccess", "ScriptedLiftPolicy"]
