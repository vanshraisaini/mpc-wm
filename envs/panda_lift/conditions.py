"""! Panda Lift benchmark conditions and the contact probe that verifies them."""

import numpy as np

from envs.base import Condition
from envs.panda_lift.env import LiftEnv
from envs.panda_lift.scripted import ScriptedLiftPolicy


CONDITIONS = (
    Condition("nominal"),
    Condition("mass_0.5x", {"cube_mass_scale": 0.5}),
    Condition("mass_2x", {"cube_mass_scale": 2.0}),
    Condition("mass_4x", {"cube_mass_scale": 4.0}),
    Condition("friction_0.5x", {"cube_friction_scale": 0.5}),
    Condition("friction_2x", {"cube_friction_scale": 2.0}),
)


def _cube_properties(env: LiftEnv) -> dict:
    lift = env._env
    model = lift.sim.model._model
    return {
        "mass_kg": float(model.body_mass[lift.cube_body_id]),
        "inertia_kg_m2": model.body_inertia[lift.cube_body_id].tolist(),
        "geom_friction": model.geom(lift.cube.contact_geoms[0]).friction.tolist(),
    }


def diagnose_contacts(condition: Condition, seed: int) -> dict:
    """! Verify applied cube properties and sample effective contact pairs in one scripted episode."""
    env = LiftEnv(seed, **condition.env_kwargs)
    try:
        nominal = _cube_properties(env)
        state, goal = env.reset()
        applied = _cube_properties(env)
        mass_scale = condition.env_kwargs.get("cube_mass_scale", 1.0)
        friction_scale = condition.env_kwargs.get("cube_friction_scale", 1.0)
        scales = (mass_scale, mass_scale, friction_scale)
        for key, scale in zip(nominal, scales, strict=True):
            np.testing.assert_array_equal(applied[key], np.asarray(nominal[key]) * scale)

        lift = env._env
        model = lift.sim.model._model
        data = lift.sim.data._data
        cube_id = model.geom(lift.cube.contact_geoms[0]).id
        pads = lift.robots[0].gripper["right"].important_geoms
        pairs = {
            "table": "table_collision",
            "left_fingerpad": pads["left_fingerpad"][0],
            "right_fingerpad": pads["right_fingerpad"][0],
        }
        labels = {model.geom(name).id: label for label, name in pairs.items()}
        observed = {label: set() for label in pairs}
        policy = ScriptedLiftPolicy(goal)
        for _ in range(env.episode_steps):
            state = env.step(policy(state))
            for contact in data.contact:
                if cube_id not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                    continue
                other_id = contact.geom2 if contact.geom1 == cube_id else contact.geom1
                if other_id in labels:
                    observed[labels[other_id]].add((contact.dim, tuple(contact.friction)))

        contacts = {
            label: {
                "geom": pairs[label],
                "observed": [
                    {"dim": dim, "friction": friction} for dim, friction in sorted(values)
                ],
            }
            for label, values in observed.items()
        }
        return {"reset_seed": seed, "applied_cube": applied, "effective_contacts": contacts}
    finally:
        env.close()
