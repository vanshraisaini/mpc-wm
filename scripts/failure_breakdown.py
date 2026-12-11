"""! Sort a PickPlaceCan benchmark's failed episodes by where the can ended up.

Run from the repository root on a finished benchmark folder (it reads episodes.csv only):
    python -m scripts.failure_breakdown results/pick_place_can/bench_full_dino_state60_mlp

Final distance from the can to the goal (m), as seen in the failure videos:
  0.55 and up     never left the start bin (missed grasp, or knocked over on the way down)
  0.15 to 0.55    picked up but lost on the way (dropped at the wall, left on the divider, slipped)
  under 0.15      reached the goal bin but not counted (outside the compartment or not released)
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("never left the start bin", "lost on the way", "near the goal, not counted")


def kind(distance: float) -> str:
    if distance >= 0.55:
        return KINDS[0]
    if distance >= 0.15:
        return KINDS[1]
    return KINDS[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sort a PickPlaceCan benchmark's failures by final distance.")
    parser.add_argument("benchmark", type=Path, help="Benchmark folder holding episodes.csv.")
    args = parser.parse_args()
    with (args.benchmark / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))

    by_condition: dict[str, Counter] = defaultdict(Counter)
    failures = []
    for r in rows:
        if int(r["success"]):
            by_condition[r["condition"]]["success"] += 1
            continue
        distance = float(r["final_distance"])
        by_condition[r["condition"]][kind(distance)] += 1
        failures.append((r["condition"], int(r["reset_seed"]), int(r["planner_group"]), distance))

    header = ["condition", "success", *KINDS]
    print("  ".join(f"{h:>26}" if i else f"{h:<14}" for i, h in enumerate(header)))
    total: Counter = Counter()
    for condition, counts in by_condition.items():
        total.update(counts)
        print("  ".join([f"{condition:<14}"] + [f"{counts[h]:>26}" for h in header[1:]]))
    print("  ".join([f"{'all':<14}"] + [f"{total[h]:>26}" for h in header[1:]]))
    print("\nExamples to record (condition, reset seed, planner group, final distance):")
    for k in KINDS:
        for condition, seed, group, distance in [w for w in failures if kind(w[3]) == k][:2]:
            print(f"  {k:<28} {condition:<14} seed {seed}  group {group}  {distance:.3f} m")


if __name__ == "__main__":
    main()
