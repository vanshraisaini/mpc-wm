import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import repeat
from pathlib import Path

import mujoco
import numpy as np
import robosuite

from mpc_baseline.evaluate import DEFAULT_MPPI_CONFIG, evaluate_mppi_episode
from mpc_baseline.lift_env import CONTROL_FREQ, HORIZON, LiftEnv
from mpc_baseline.scripted import ScriptedLiftPolicy


RESET_SEEDS = tuple(range(1000, 1050))
PLANNER_GROUPS = (0, 1, 2)
CONTROL_PERIOD_MS = 1000.0 / CONTROL_FREQ
DEFAULT_OUTPUT_DIR = Path("results/mpc-baseline")


@dataclass(frozen=True)
class Condition:
    name: str
    cube_mass_scale: float = 1.0
    cube_friction_scale: float = 1.0

    def make_env(self, reset_seed: int) -> LiftEnv:
        return LiftEnv(
            reset_seed,
            cube_mass_scale=self.cube_mass_scale,
            cube_friction_scale=self.cube_friction_scale,
        )


CONDITIONS = (
    Condition("nominal"),
    Condition("mass_0.5x", cube_mass_scale=0.5),
    Condition("mass_2x", cube_mass_scale=2.0),
    Condition("mass_4x", cube_mass_scale=4.0),
    Condition("friction_0.5x", cube_friction_scale=0.5),
    Condition("friction_2x", cube_friction_scale=2.0),
)


def _cube_properties(env: LiftEnv) -> dict:
    lift = env._env
    model = lift.sim.model._model
    return {
        "mass_kg": float(model.body_mass[lift.cube_body_id]),
        "inertia_kg_m2": model.body_inertia[lift.cube_body_id].tolist(),
        "geom_friction": model.geom(lift.cube.contact_geoms[0]).friction.tolist(),
    }


def _diagnose_contacts(condition: Condition) -> dict:
    """! Verify applied cube properties and sample effective contact pairs in one scripted episode."""
    seed = RESET_SEEDS[0]
    env = condition.make_env(seed)
    try:
        nominal = _cube_properties(env)
        state, goal = env.reset()
        applied = _cube_properties(env)
        scales = (condition.cube_mass_scale, condition.cube_mass_scale, condition.cube_friction_scale)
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
        policy = ScriptedLiftPolicy()
        for _ in range(HORIZON):
            state = env.step(policy(state, goal))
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


def _run_condition(
    condition: Condition, reset_seeds: tuple[int, ...], groups: tuple[int, ...]
) -> tuple[list[dict], np.ndarray]:
    episode_count = len(reset_seeds) * len(groups)
    print(f"{condition.name}: starting {episode_count} episodes", flush=True)
    rows = []
    timings = np.empty((episode_count, HORIZON))
    for group in groups:
        for reset_seed in reset_seeds:
            # Pair both the environment and planner seeds across all conditions.
            rng_state = np.random.SeedSequence([reset_seed, group]).generate_state(1, dtype=np.uint64)
            planner_seed = int(rng_state[0])
            env = condition.make_env(reset_seed)
            try:
                result = evaluate_mppi_episode(env, planner_seed=planner_seed)
            finally:
                env.close()

            timings[len(rows)] = result.planning_times_s
            p50_ms, p95_ms = 1000.0 * np.percentile(result.planning_times_s, [50, 95])
            rows.append({
                "condition": condition.name,
                "reset_seed": reset_seed,
                "planner_group": group,
                "planner_seed": planner_seed,
                "success": int(result.success),
                "final_distance_m": result.final_distance_m,
                "planning_p50_ms": p50_ms,
                "planning_p95_ms": p95_ms,
            })
            if len(rows) % 25 == 0 or len(rows) == episode_count:
                print(f"{condition.name}: {len(rows)}/{episode_count} episodes", flush=True)
    return rows, timings


def _summarize(rows: list[dict], timings: np.ndarray) -> dict:
    p50_ms, p95_ms = 1000.0 * np.percentile(timings, [50, 95])
    successes = sum(row["success"] for row in rows)
    return {
        "condition": rows[0]["condition"],
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
        "mean_final_distance_m": float(np.mean([row["final_distance_m"] for row in rows])),
        "planning_calls": timings.size,
        "planning_p50_ms": p50_ms,
        "planning_p95_ms": p95_ms,
        "control_period_ms": CONTROL_PERIOD_MS,
        "planning_p95_within_control_period": bool(p95_ms <= CONTROL_PERIOD_MS),
        "planning_calls_over_control_period": int(np.count_nonzero(timings > 1.0 / CONTROL_FREQ)),
    }


def main() -> None:
    """! Run and save the paired, held-out Panda Lift MPPI benchmark."""
    parser = argparse.ArgumentParser(description="Run the paired, held-out Panda Lift MPPI benchmark.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent conditions.")
    parser.add_argument(
        "--episodes", type=int, default=len(RESET_SEEDS),
        help="Number of held-out reset seeds per condition and planner group.",
    )
    parser.add_argument(
        "--planner-groups", type=int, choices=range(1, len(PLANNER_GROUPS) + 1),
        default=len(PLANNER_GROUPS), help="Number of independent planner RNG groups.",
    )
    args = parser.parse_args()
    if not 1 <= args.episodes <= len(RESET_SEEDS):
        parser.error(f"--episodes must be between 1 and {len(RESET_SEEDS)}")
    if not 1 <= args.workers <= len(CONDITIONS):
        parser.error(f"--workers must be between 1 and {len(CONDITIONS)}")

    reset_seeds = RESET_SEEDS[:args.episodes]
    groups = PLANNER_GROUPS[:args.planner_groups]
    diagnostics = {}
    for condition in CONDITIONS:
        print(f"{condition.name}: probing cube contacts", flush=True)
        diagnostics[condition.name] = _diagnose_contacts(condition)

    config = {
        "mppi": asdict(DEFAULT_MPPI_CONFIG),
        "control_steps": HORIZON,
        "control_hz": CONTROL_FREQ,
        "reset_seeds": reset_seeds,
        "planner_groups": groups,
        "planner_seed_rule": "SeedSequence([reset_seed, planner_group]).generate_state(1, dtype=uint64)[0]",
        "workers": args.workers,
        "versions": {
            "mujoco": mujoco.__version__, "robosuite": robosuite.__version__, "numpy": np.__version__,
        },
        "conditions": [asdict(condition) for condition in CONDITIONS],
        "contact_diagnostics": diagnostics,
    }
    if args.workers == 1:
        results = [_run_condition(condition, reset_seeds, groups) for condition in CONDITIONS]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_run_condition, CONDITIONS, repeat(reset_seeds), repeat(groups)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0][0][0]))
        writer.writeheader()
        for rows, _ in results:
            writer.writerows(rows)
    np.savez_compressed(
        args.output_dir / "planning_times.npz",
        planning_times_s=np.concatenate([timings for _, timings in results]),
    )
    summary = [_summarize(rows, timings) for rows, timings in results]
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for entry in summary:
        print(
            f"{entry['condition']}: {entry['successes']}/{entry['episodes']} successes, "
            f"mean final distance {entry['mean_final_distance_m']:.4f} m, "
            f"planning p50/p95 {entry['planning_p50_ms']:.3f}/{entry['planning_p95_ms']:.3f} ms "
            f"(control period {CONTROL_PERIOD_MS:g} ms)"
        )
    print(f"Saved benchmark in {args.output_dir}")


if __name__ == "__main__":
    main()
