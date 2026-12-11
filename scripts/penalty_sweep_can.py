"""! Ensemble penalty sweep for the learned Pick Can controller on the development seeds.

    python -m scripts.penalty_sweep_can 2>&1 | tee results/pick_place_can/penalty_sweep.log

Runs reset seeds 800-823 (never the held-out seeds 1000-1049) with penalties 0, 30, 60 and 100,
everything else as in scripts/pick_can_method2.sh: dino_state60_mlp, smooth 0.7, align_radius 0.01.
Episodes are interleaved by seed, so the running totals stay comparable if you stop early.
Failures are sorted as in scripts.failure_breakdown by the final distance to the goal.
"""
import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

MODEL = "results/pick_place_can/models/dino_state60_mlp"
PENALTIES = (0.0, 30.0, 60.0, 100.0)
SEEDS = range(800, 824)
FIXED = {"smooth": 0.7, "align_radius": 0.01}
WORKERS = int(os.environ.get("WORKERS", "3"))
OUT = Path("results/pick_place_can/penalty_sweep.csv")


def kind(distance: float) -> str:
    if distance >= 0.55:
        return "never left"
    if distance >= 0.15:
        return "lost on way"
    return "near goal"


def run(penalty: float, seed: int) -> tuple[float, int, bool, float]:
    from envs import get_spec
    from envs.rollout import run_episode
    from mpc_baseline.models import get_mpc_setup
    from mpc_baseline.policy import mppi_policy

    setup = get_mpc_setup("pick_place_can", MODEL, uncertainty_weight=penalty, model_kwargs=FIXED)
    assert setup.model_kwargs["uncertainty_weight"] == penalty, setup.model_kwargs
    env = get_spec("pick_place_can").make_env(seed, **setup.env_kwargs)
    try:
        result = run_episode(env, mppi_policy(setup, planner_seed=seed))
    finally:
        env.close()
    return penalty, seed, bool(result.success), float(result.final_distance)


def main() -> None:
    wins, done = defaultdict(int), defaultdict(int)
    fails = defaultdict(lambda: defaultdict(int))
    rows = []
    jobs = [(p, s) for s in SEEDS for p in PENALTIES]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(run, p, s) for p, s in jobs]
        for future in as_completed(futures):
            penalty, seed, success, distance = future.result()
            done[penalty] += 1
            wins[penalty] += success
            if not success:
                fails[penalty][kind(distance)] += 1
            rows.append({"penalty": penalty, "seed": seed, "success": int(success),
                         "final_distance": round(distance, 4)})
            print(f"penalty {penalty:>5.0f}  seed {seed}  {'ok  ' if success else 'FAIL'}  "
                  f"final {distance:.3f} m   running: "
                  + "  ".join(f"{p:.0f}={wins[p]}/{done[p]}" for p in PENALTIES), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["penalty"], r["seed"])))
    print("\nSUMMARY (development seeds 800-823)")
    print(f"{'penalty':>8} {'success':>9} {'never left':>11} {'lost on way':>12} {'near goal':>10}")
    for p in PENALTIES:
        f = fails[p]
        print(f"{p:>8.0f} {wins[p]:>6}/{done[p]:<2} {f['never left']:>11} {f['lost on way']:>12} {f['near goal']:>10}")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
