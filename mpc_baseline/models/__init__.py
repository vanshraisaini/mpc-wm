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


def get_mpc_setup(env_name: str, model_path=None, uncertainty_weight=None, model_kwargs=None) -> MPCSetup:
    """! Return the MPCSetup for a registered environment.

    With model_path, return the same MPPI settings planning through a learned dynamics
    model or ensemble instead (world_model.state_model), or through a latent world model
    when model_path is its directory (world_model.latent); uncertainty_weight then sets
    the ensemble disagreement penalty. model_kwargs overrides the cost model's settings,
    for example {"goal_weight": 0.3}.
    """
    setup = _base_setup(env_name, model_path, uncertainty_weight)
    if model_kwargs:
        import dataclasses

        setup = dataclasses.replace(setup, model_kwargs={**setup.model_kwargs, **model_kwargs})
    return setup


def _base_setup(env_name: str, model_path, uncertainty_weight) -> MPCSetup:
    if model_path is not None:
        from world_model.dino_state import dino_state_setup, is_dino_state_model
        from world_model.latent import is_latent_model, latent_setup
        from world_model.state_model import learned_setup

        if is_dino_state_model(model_path):
            return dino_state_setup(env_name, model_path, uncertainty_weight)
        if is_latent_model(model_path):
            return latent_setup(env_name, model_path, uncertainty_weight)
        return learned_setup(env_name, model_path, uncertainty_weight)
    try:
        module_name, attr = _REGISTRY[env_name].split(":")
    except KeyError:
        raise KeyError(f"No MPC setup for {env_name!r}; available: {mpc_env_names()}") from None
    return getattr(import_module(module_name), attr)


__all__ = ["CostModel", "MPCSetup", "get_mpc_setup", "mpc_env_names", "parse_model_kwargs"]


def parse_model_kwargs(parser, items) -> dict:
    """! Parse NAME=VALUE command-line overrides; numbers become floats, other values stay text."""
    out = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or not name:
            parser.error(f"--model-kwarg expects NAME=VALUE, got {item!r}")
        try:
            out[name] = float(value)
        except ValueError:
            out[name] = value
    return out
