"""! Environment registry.

Each entry maps a name to the module path of its EnvSpec. Specs import lazily, so an
environment's simulator dependencies load only when that environment is used.
To add an environment, create a package under envs/ that defines an EnvSpec
and add one line here.
"""

from importlib import import_module

from envs.base import EnvSpec

_REGISTRY = {
    "panda_lift": "envs.panda_lift:SPEC",
    "pick_place_can": "envs.pick_place_can:SPEC",
}


def env_names() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def get_spec(name: str) -> EnvSpec:
    """! Return the EnvSpec registered under name."""
    try:
        module_name, attr = _REGISTRY[name].split(":")
    except KeyError:
        raise KeyError(f"Unknown environment {name!r}; choose from {env_names()}") from None
    return getattr(import_module(module_name), attr)
