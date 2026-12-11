"""! Paired, held-out MPPI benchmark across an environment's conditions."""

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib import metadata
from itertools import repeat
from pathlib import Path

import numpy as np

from envs import get_spec
from envs.base import Condition
from envs.rollout import run_episode
from mpc_baseline.models import get_mpc_setup
from mpc_baseline.policy import mppi_policy


RESET_SEEDS = tuple(range(1000, 1050))
PLANNER_GROUPS = (0, 1, 2)
PLANNER_SEED_RULE = "SeedSequence([reset_seed, planner_group]).generate_state(1, dtype=uint64)[0]"
RECORDED_PACKAGES = ("numpy", "mujoco", "robosuite")
# Print a progress line after this many episodes of a condition.
PROGRESS_EVERY = 5


def progress_line(name: str, done: int, total: int, elapsed_s: float, successes: int, width: int = 20) -> str:
    """! For example "nominal [######..............] 45/150  ok 40  12m elapsed, about 28m left"."""
    filled = round(width * done / total)
    left = elapsed_s / done * (total - done) if done else 0.0
    return (f"{name} [{'#' * filled}{'.' * (width - filled)}] {done}/{total}  ok {successes}  "
            f"{elapsed_s / 60:.0f}m elapsed, about {left / 60:.0f}m left")


def planner_seed(reset_seed: int, group: int) -> int:
    """! Pair both the environment and planner seeds across all conditions."""
    state = np.random.SeedSequence([reset_seed, group]).generate_state(1, dtype=np.uint64)
    return int(state[0])


def run_condition(
    env_name: str,
    condition: Condition,
    reset_seeds: tuple[int, ...],
    groups: tuple[int, ...],
    model_path: str | None = None,
    uncertainty_weight: float | None = None,
    model_kwargs: dict | None = None,
) -> tuple[list[dict], np.ndarray]:
    """! Run every (planner group, reset seed) pair in fresh environments for one condition."""
    spec = get_spec(env_name)
    setup = get_mpc_setup(env_name, model_path, uncertainty_weight, model_kwargs)
    episode_count = len(reset_seeds) * len(groups)
    print(f"{condition.name}: starting {episode_count} episodes", flush=True)
    rows = []
    timings = None
    start = time.monotonic()
    for group in groups:
        for reset_seed in reset_seeds:
            seed = planner_seed(reset_seed, group)
            env = spec.make_env(reset_seed, **condition.env_kwargs, **setup.env_kwargs)
            try:
                result = run_episode(env, mppi_policy(setup, planner_seed=seed))
            finally:
                env.close()

            if timings is None:
                timings = np.empty((episode_count, len(result.policy_times_s)))
            timings[len(rows)] = result.policy_times_s
            p50_ms, p95_ms = 1000.0 * np.percentile(result.policy_times_s, [50, 95])
            rows.append({
                "condition": condition.name,
                "reset_seed": reset_seed,
                "planner_group": group,
                "planner_seed": seed,
                "success": int(result.success),
                "final_distance": result.final_distance,
                "planning_p50_ms": p50_ms,
                "planning_p95_ms": p95_ms,
            })
            if len(rows) % PROGRESS_EVERY == 0 or len(rows) == episode_count:
                print(progress_line(condition.name, len(rows), episode_count, time.monotonic() - start,
                                    sum(r["success"] for r in rows)), flush=True)
    return rows, timings


def summarize(rows: list[dict], timings: np.ndarray, control_freq: int) -> dict:
    control_period_ms = 1000.0 / control_freq
    p50_ms, p95_ms = 1000.0 * np.percentile(timings, [50, 95])
    successes = sum(row["success"] for row in rows)
    return {
        "condition": rows[0]["condition"],
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
        "mean_final_distance": float(np.mean([row["final_distance"] for row in rows])),
        "planning_calls": timings.size,
        "planning_p50_ms": p50_ms,
        "planning_p95_ms": p95_ms,
        "control_period_ms": control_period_ms,
        "planning_p95_within_control_period": bool(p95_ms <= control_period_ms),
        "planning_calls_over_control_period": int(np.count_nonzero(timings > 1.0 / control_freq)),
    }


def _versions() -> dict[str, str]:
    versions = {}
    for package in RECORDED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return versions


def run_benchmark(
    env_name: str,
    output_dir: Path,
    *,
    reset_seeds: tuple[int, ...] = RESET_SEEDS,
    groups: tuple[int, ...] = PLANNER_GROUPS,
    workers: int = 1,
    model_path: str | None = None,
    conditions: tuple[str, ...] | None = None,
    uncertainty_weight: float | None = None,
    model_kwargs: dict | None = None,
) -> list[dict]:
    """! Run all conditions, write episodes.csv, planning_times.npz, summary.json, config.json.

    model_path plans through a learned dynamics model or ensemble, with uncertainty_weight
    as its disagreement penalty; conditions limits the run to the named conditions.
    """
    spec = get_spec(env_name)
    setup = get_mpc_setup(env_name, model_path, uncertainty_weight, model_kwargs)
    selected = tuple(c for c in spec.conditions if conditions is None or c.name in conditions)
    diagnostics = {}
    if spec.diagnose is not None:
        for condition in selected:
            print(f"{condition.name}: running diagnostics", flush=True)
            diagnostics[condition.name] = spec.diagnose(condition, reset_seeds[0])

    probe = spec.make_env(reset_seeds[0])
    control_freq, episode_steps = probe.control_freq, probe.episode_steps
    probe.close()

    config = {
        "env": env_name,
        "mppi": asdict(setup.mppi),
        "model": setup.model_kwargs,
        "control_steps": episode_steps,
        "control_hz": control_freq,
        "reset_seeds": reset_seeds,
        "planner_groups": groups,
        "planner_seed_rule": PLANNER_SEED_RULE,
        "workers": workers,
        "versions": _versions(),
        "model_path": model_path,
        "model_kwargs_overrides": model_kwargs or {},
        "conditions": [asdict(condition) for condition in selected],
        "diagnostics": diagnostics,
    }
    if workers == 1:
        results = [
            run_condition(env_name, c, reset_seeds, groups, model_path, uncertainty_weight, model_kwargs)
            for c in selected
        ]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(
                run_condition, repeat(env_name), selected, repeat(reset_seeds), repeat(groups),
                repeat(model_path), repeat(uncertainty_weight), repeat(model_kwargs),
            ))

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0][0][0]))
        writer.writeheader()
        for rows, _ in results:
            writer.writerows(rows)
    np.savez_compressed(
        output_dir / "planning_times.npz",
        planning_times_s=np.concatenate([timings for _, timings in results]),
    )
    summary = [summarize(rows, timings, control_freq) for rows, timings in results]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return summary
