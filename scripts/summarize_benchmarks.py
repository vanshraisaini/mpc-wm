"""! Combine benchmark results: one row per method, training seeds pooled, per condition.

The proposal reports 50 evaluation episodes x 3 training seeds. Benchmark each seed's
model with --planner-groups 1 into its own directory, then pass the directories of one
method together, as NAME=DIR,DIR,...:
    python -m scripts.summarize_benchmarks \\
        baseline=results/panda_lift/bench_analytical \\
        "method 2=results/panda_lift/bench_dino_state_s0,results/panda_lift/bench_dino_state_s1,results/panda_lift/bench_dino_state_s2"
Each cell shows successes / episodes over all seeds, then the mean and standard deviation
of the per-seed success rate when there are several seeds. --markdown prints a table.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load(dirs: list[Path]) -> dict[str, list[dict]]:
    """! Condition name to the summary rows of each directory (one per training seed)."""
    rows: dict[str, list[dict]] = {}
    for directory in dirs:
        for row in json.loads((directory / "summary.json").read_text()):
            rows.setdefault(row["condition"], []).append(row)
    return rows


def cell(rows: list[dict]) -> str:
    successes = sum(r["successes"] for r in rows)
    episodes = sum(r["episodes"] for r in rows)
    text = f"{successes}/{episodes}"
    if len(rows) > 1:
        rates = [100 * r["success_rate"] for r in rows]
        text += f" ({np.mean(rates):.0f} ± {np.std(rates):.0f}%)"
    else:
        text += f" ({100 * successes / episodes:.0f}%)"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine benchmark summaries across training seeds.")
    parser.add_argument("methods", nargs="+", help="NAME=DIR[,DIR...]")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()

    methods = []
    for item in args.methods:
        name, sep, dirs = item.partition("=")
        if not sep:
            parser.error(f"expected NAME=DIR[,DIR...], got {item!r}")
        paths = [Path(d) for d in dirs.split(",") if d]
        missing = [str(p) for p in paths if not (p / "summary.json").exists()]
        if missing:
            parser.error(f"no summary.json in {missing}")
        methods.append((name, load(paths)))

    conditions = []
    for _, rows in methods:
        conditions += [c for c in rows if c not in conditions]
    header = ["method", *conditions, "planning p50 (ms)"]
    table = []
    for name, rows in methods:
        timing = [r["planning_p50_ms"] for group in rows.values() for r in group]
        table.append([name, *(cell(rows[c]) if c in rows else "-" for c in conditions), f"{np.median(timing):.0f}"])
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for line in table:
            print("| " + " | ".join(line) + " |")
    else:
        widths = [max(len(str(row[i])) for row in [header, *table]) for i in range(len(header))]
        for line in [header, *table]:
            print("  ".join(str(v).ljust(w) for v, w in zip(line, widths)))


if __name__ == "__main__":
    main()
