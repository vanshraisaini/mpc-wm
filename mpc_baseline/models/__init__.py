"""! MPC setups by environment name.

Each entry maps a registered environment name (see envs) to the module path of its
MPCSetup. Setups import lazily, like environments. To plan in a new environment, write
its cost model and MPCSetup in mpc_baseline/models/<name>.py and add one line here.
"""

from importlib import import_module

from mpc_baseline.models.base import CostModel, MPCSetup

_REGISTRY = {
    "panda_lift": "mpc_baseline.models.panda_lift:MPC_SETUP",
    "pick_place_can": "mpc_baseline.models.pick_place_can:MPC_SETUP",
}


def mpc_env_names() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def get_mpc_setup(env_name: str) -> MPCSetup:
    """! Return the MPCSetup for a registered environment."""
    try:
        module_name, attr = _REGISTRY[env_name].split(":")
    except KeyError:
        raise KeyError(f"No MPC setup for {env_name!r}; available: {mpc_env_names()}") from None
    return getattr(import_module(module_name), attr)


__all__ = ["CostModel", "MPCSetup", "get_mpc_setup", "mpc_env_names"]
