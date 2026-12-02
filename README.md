# mpc-wm

Robot manipulation experiments built on [robosuite](https://robosuite.ai/) (MuJoCo) and [robomimic](https://github.com/ARISE-Initiative/robomimic).

## Setup

Requires Python 3.12 and `git` (robomimic is installed from GitHub).

```bash
# Create and activate a virtual environment
python3.12 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the random-action demo

`scripts/random_action.py` creates a robosuite `Lift` environment with a Panda arm and runs 1000 steps of uniformly random actions, rendering the simulation in a window and printing the reward every 100 steps.

```bash
source venv/bin/activate
python scripts/random_action.py
```

The script opens an on-screen viewer (`has_renderer=True`), so it needs a display. On a headless machine, set `has_renderer=False` and remove the `env.render()` call.

## Evaluate the headless Panda Lift baseline

With the environment from Setup activated, run a policy from the repository root.

```bash
python -m mpc_baseline.evaluate --policy random --episodes 3 --seed 0
python -m mpc_baseline.evaluate --policy scripted --episodes 3 --seed 0
python -m mpc_baseline.evaluate --policy mppi --episodes 3 --seed 0 --planner-seed 0
```

Each episode samples a cube placement and runs for 200 steps at 20 Hz. The
normalized action is `[dx, dy, dz, gripper]`. Each translation axis commands
up to 0.05 m in the world frame while the controller holds the reset
orientation. The gripper opens at `-1` and closes at `+1`.

The goal uses the cube's reset x and y coordinates and a height 0.10 m above
the table. An episode succeeds when both finger pads touch the cube and its
height stays within 0.02 m of the goal height for 10 consecutive steps.
The evaluator reports success and the final Euclidean cube-to-goal distance
in meters for each episode.

MPPI plans from the measured end-effector and cube positions and pad contacts at
every step. It scores sampled action sequences with the analytical lift model
and applies only the first action before measuring again. The evaluator reports
each episode's median planning latency and the median and 95th percentile across
all planning calls in milliseconds. These timings cover sampling, scoring,
and updating the plan. Each episode starts a fresh planner using
`--planner-seed` plus the zero-based episode index. `--seed` controls the
simulator's reset stream.

The frozen evaluator defaults use 1,024 samples, a 14-step horizon, temperature
0.003, and normalized xyz and gripper noise scales of 0.45 and 1.25 with 0.85
temporal correlation. The model uses approach and action cost weights of 1.0
and 0.0001 and a grasp radius of 0.015 m.

Development tuning used fresh environments with reset seeds 0–9 and a
separately seeded planner with the same integer for each episode. Configurations
were ranked by success count, mean final distance, then median planning latency.
The initial 24-step horizon and 0.02 temperature yielded 1/10 successes and
0.0791 m mean final distance. The frozen defaults yielded 7/10 successes and
0.0501 m mean final distance, with a 1.745 ms median and 1.814 ms p95 planning
latency across the 2,000 calls in a sequential run.
