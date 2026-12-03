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

MPPI plans from the measured end-effector position and last-step displacement,
cube position, finger opening, and pad contacts at every step. It scores sampled action sequences with the analytical lift model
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

The analytical model's dynamics are fit to the simulator. The arm follows a
first-order lag: each step's displacement is 0.45 times the previous one plus
0.55 times 0.26 of the commanded delta, since the OSC controller settles at about
a quarter of the command after a two-step rise. The fingers close or open by
0.007 m of total opening per step. A grasp forms when closing fingers pass the
0.059 m cube width with the end effector within the grasp radius of the cube
center, about five closing steps from fully open. A held cube is released only
after about seven open commands, when the opening has grown by 0.0018 m at
0.0003 m per step.

Development tuning used fresh environments with reset seeds 0–9 and a
separately seeded planner with the same integer for each episode. Configurations
were ranked by success count, mean final distance, then median planning latency.
The initial 24-step horizon and 0.02 temperature yielded 1/10 successes and
0.0791 m mean final distance. The frozen defaults yielded 7/10 successes and
0.0501 m mean final distance, with a 1.745 ms median and 1.814 ms p95 planning
latency across the 2,000 calls in a sequential run. Those results used an
earlier model that moved the arm by the full commanded delta and grasped or
released the cube instantly. The fitted dynamics above were compared on
reset seeds 0–19 in fresh environments: the earlier model scored
11/20 and the fitted model 18/20, with 0.0645 m and 0.0110 m mean final
distance.

### Export videos

Use `--video-dir` with any evaluator policy to save a 10-second MP4 for each
episode. The default side view shows the gripper and cube as they move above
the table. You can select `agentview` or `frontview` with `--camera`.

```bash
python -m mpc_baseline.evaluate --policy mppi --seed 0 --planner-seed 0 \
  --video-dir results/mpc-baseline/videos
```

Recording uses the simulator's offscreen renderer and the installed ImageIO
FFmpeg package. Use `MUJOCO_GL=egl` on a Linux machine with an EGL backend if
needed. Each video has 200 frames at 20 fps. Planning latency excludes rendering
and encoding.

## Run the held-out MPPI benchmark

Run from the repository root with the virtual environment activated. This
command distributes the six conditions across six workers.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -u -m mpc_baseline.benchmark \
  --workers 6 --output-dir results/mpc-baseline
```

The full benchmark runs 900 episodes, with 50 held-out reset seeds (1000–1049)
and three independent planner RNG groups (0–2) in each condition. Each episode
starts a fresh environment with its reset seed and a fresh planner with the
frozen evaluator defaults above. The benchmark derives the planner seed from
`SeedSequence([reset_seed, planner_group])`. Each seed pair repeats across
nominal, cube mass at 0.5×, 2×, and 4×, and cube geom friction at 0.5× and 2×.
A mass change scales the cube's inertia by the same factor. A friction change
scales all three cube geom friction coefficients.

The output directory contains the following files.

- `episodes.csv` records each condition, reset seed, planner group and seed,
  success, final cube-to-goal distance in meters, and planner p50 and p95 in
  milliseconds.
- `planning_times.npz` stores `planning_times_s` with one row per CSV row and
  200 columns for the planner calls in that episode.
- `summary.json` gives per-condition success rate, mean final distance, pooled
  planner p50 and p95, and the number of planner calls above 50 ms, the 20 Hz
  control period. The timings measure planner calls under the configured worker
  load. Use `--workers 1` to run conditions sequentially.
- `config.json` records planner settings, seeds, software versions, and a
  scripted contact probe at reset seed 1000 for each condition. The probe
  verifies the applied cube mass, inertia, and geom friction, and records the
  active contact dimension and friction vector for the cube against the table
  and each finger pad. For dimension 3, the vector's first two entries are the
  sliding coefficients. The probe runs before timed episodes. MuJoCo combines
  the two geoms' properties at each contact, so scaling cube geom friction can
  leave the observed contact friction unchanged.

For a six-episode smoke run, use a separate output directory.

```bash
OPENBLAS_NUM_THREADS=1 python -m mpc_baseline.benchmark --episodes 1 --planner-groups 1 \
  --output-dir /tmp/mpc-baseline-smoke
```

### Recorded run

The 900-episode run used six workers on CPU cores 0–5 (`taskset -c 0-5`)
and one OpenBLAS thread per process. All 180,000 planner calls finished within
the 50 ms control period.

| Condition | Successes | Mean final distance (m) | Planner p50 (ms) | Planner p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 138/150 | 0.0125 | 3.289 | 3.613 |
| Cube mass 0.5× | 135/150 | 0.0150 | 3.283 | 3.586 |
| Cube mass 2× | 133/150 | 0.0132 | 3.319 | 3.537 |
| Cube mass 4× | 123/150 | 0.0219 | 3.316 | 3.616 |
| Cube geom friction 0.5× | 138/150 | 0.0125 | 3.306 | 3.539 |
| Cube geom friction 2× | 133/150 | 0.0151 | 3.321 | 3.604 |

The earlier model, with full commanded motion and an instant gripper, scored
65, 67, 63, 71, 65, and 70 successes out of 150 in the same condition order,
with 0.0617–0.0794 m mean final distance and planner p50 near 1.8 ms.

The scripted probe observed contact dimension 3 for the table and both finger
pads in all six conditions. The measured sliding coefficient was 2.0 at each pad
in every condition. The table coefficient was 1.0 for nominal, all mass
conditions, and 0.5× cube geom friction. It rose to 2.0 at 2× cube geom friction.
The 0.5× friction condition also reproduced the nominal success flag and final
distance for every seed pair.
