# Running the MPC baseline

Run every command from the repository root with a Python environment that has
the packages in `requirements.txt` (robosuite 1.5.2, MuJoCo 3.3.1). Activate it
first, for example `source venv/bin/activate`.

Pick the environment with `--env`:

| Environment | `--env` | Task | Episode |
| --- | --- | --- | --- |
| Panda Lift | `panda_lift` | Lift a cube 0.10 m above the table and hold it | 200 steps at 20 Hz |
| PickPlaceCan | `pick_place_can` | Move a can from the left bin into its compartment of the right bin | 400 steps at 20 Hz |

## Panda Lift

```bash
# Evaluate MPPI on 3 episodes
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env panda_lift --policy mppi \
  --episodes 3 --seed 0 --planner-seed 0

# Same, saving one MP4 per episode (cameras: sideview, agentview, frontview)
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env panda_lift --policy mppi \
  --episodes 3 --seed 0 --planner-seed 0 --video-dir results/panda_lift/videos --camera sideview

# Held-out benchmark: 900 episodes over 6 conditions, one worker per condition
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -u -m scripts.benchmark \
  --env panda_lift --workers 6
```

## PickPlaceCan

```bash
# Evaluate MPPI on 3 episodes
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env pick_place_can --policy mppi \
  --episodes 3 --seed 0 --planner-seed 0

# Same, saving one MP4 per episode (cameras: frontview, birdview, agentview)
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env pick_place_can --policy mppi \
  --episodes 3 --seed 0 --planner-seed 0 --video-dir results/pick_place_can/videos --camera frontview

# Held-out benchmark: 150 episodes, nominal condition only, so it runs in one worker
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -u -m scripts.benchmark \
  --env pick_place_can
```

## Options shared by every environment

- **Evaluate** (`scripts.evaluate`): `--policy` is `mppi`, `scripted`, or
  `random`. It prints success, final distance, and planning time per episode,
  then a summary. On a headless Linux machine, set `MUJOCO_GL=egl` if video
  rendering fails.
- **Benchmark** (`scripts.benchmark`): runs held-out reset seeds 1000–1049 with 3
  planner seed groups per condition. It writes `episodes.csv`, `summary.json`,
  `config.json`, and `planning_times.npz` to `results/<env>/mppi-benchmark`, or
  to `--output-dir`. For a short smoke run, add
  `--episodes 1 --planner-groups 1 --output-dir /tmp/smoke`.
- **Tuning** (`scripts.sweep_mppi`): scores MPPI on development seeds. `--set`
  overrides `MPPIConfig` fields and `--model` overrides cost-model arguments.
  Keep tuning seeds apart from the held-out seeds 1000–1049.

  ```bash
  OPENBLAS_NUM_THREADS=1 python -m scripts.sweep_mppi --env pick_place_can --seeds 0-20 \
    --model hover_height=0.12
  ```

## Image observations (for the learned world model)

`LiftEnv` can add camera images and proprioception to every state. Planners that
use ground-truth state ignore them. The default env renders nothing extra.

```python
from envs.panda_lift import LiftEnv

env = LiftEnv(seed=0, image_cameras=("agentview", "robot0_eye_in_hand"))  # 84x84 by default
state, goal = env.reset()
state.images["agentview"]  # (84, 84, 3) uint8 RGB, top row first
state.proprio              # [eef_pos(3), eef_quat(4), gripper_qpos(2)]
```

`cube_pos` and `grasped` are still in the state, but they are privileged: use them only
as training labels. To check the images by eye:

```bash
python -m scripts.preview_images --cameras agentview robot0_eye_in_hand
```

This saves `results/panda_lift/image_preview.png`, one row per camera.

## World-model data collection

`scripts.collect_data` runs random, scripted (reach–grasp–lift) and noisy scripted
episodes and writes one HDF5 file. Each episode stores 84×84 images per camera,
proprioception and actions (what the learned model sees), the privileged state and the
task cost computed from it (training labels only), and goal images for z_goal. The
layout is documented at the top of `world_model/data.py`; `read_episodes` loads a file.

```bash
pip install h5py
# Small run: 20 episodes per policy (about 3 MB per episode)
OPENBLAS_NUM_THREADS=1 python -m scripts.collect_data --episodes 20 \
  --output results/panda_lift/data/lift_small.h5
```

Each policy gets its own block of reset seeds from `--seed-start` (default 0). The
held-out benchmark seeds 1000–1049 are refused, so training data never overlaps the
evaluation episodes. `--noise` sets the action noise of `noisy_scripted` (default 0.3).

The goal observation comes from `envs.panda_lift.goal.goal_state(seed)`: in a fresh env
with the same reset seed, the scripted policy lifts the cube until the success criterion
holds, and that state's images are the goal.

## Ablation (a): learned dynamics on ground-truth state

The same MPPI (same settings, seeds and cost (1)) planning through a small learned
dynamics model instead of the analytical one. Comparing the two separates the cost of
learning dynamics from the cost of perception. Training uses scikit-learn and planning
runs the saved weights in NumPy, so this step needs no PyTorch.

```bash
pip install scikit-learn h5py
# 1. State-only data (no cameras): fast, about 30 KB per episode
OPENBLAS_NUM_THREADS=1 python -m scripts.collect_data --state-only --episodes 150 \
  --noise 0.6 --gripper-flip 0.05 --policies random scripted noisy_scripted \
  --output results/panda_lift/data/lift_state.h5
OPENBLAS_NUM_THREADS=1 python -m scripts.collect_data --state-only --episodes 300 \
  --policies offset_grasp --seed-start 450 --output results/panda_lift/data/lift_state_offset.h5
# 2. Train; prints one-step and 14-step rollout error for the learned and analytical models
python -m scripts.train_state_dynamics \
  --data results/panda_lift/data/lift_state.h5 results/panda_lift/data/lift_state_offset.h5
# 3. Plan with it
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env panda_lift --policy mppi --episodes 3 \
  --model-path results/panda_lift/models/state_dynamics.npz
OPENBLAS_NUM_THREADS=1 python -m scripts.benchmark --env panda_lift --workers 6 \
  --model-path results/panda_lift/models/state_dynamics.npz
```

`offset_grasp` matters: scripted rollouts always close the gripper exactly at the cube,
so a model trained only on them never sees a missed grasp, predicts that the cube follows
the gripper wherever it closes, and MPPI exploits that error (0/3 successes in testing).
Rollouts that grasp at random offsets, miss, and drop the cube fix this. The proposal's
on-policy rounds (collect with the learned-model MPC, retrain) are the next step.
`--conditions nominal mass_4x` runs a subset of the benchmark conditions.

### Ensemble, training seeds, and on-policy rounds

`--seeds 0 1 2` trains one model per seed (the proposal's three training seeds), saves
each as `state_dynamics_s<seed>.npz`, and saves all of them together as the ensemble
`state_dynamics.npz`. Benchmark each seed's file on its own to see seed-to-seed spread.
With the ensemble, MPPI averages the members' costs and adds `--uncertainty-weight`
times their disagreement about where the cube and end effector go (ablation b: compare
`--uncertainty-weight 0` with the default 10). Planning takes about 3x as long with
three members.

```bash
python -m scripts.train_state_dynamics --seeds 0 1 2 \
  --data results/panda_lift/data/lift_state.h5 results/panda_lift/data/lift_state_offset.h5
OPENBLAS_NUM_THREADS=1 python -m scripts.benchmark --env panda_lift --workers 2 \
  --conditions nominal mass_4x --model-path results/panda_lift/models/state_dynamics.npz \
  --uncertainty-weight 10 --output-dir results/panda_lift/bench_ensemble_w10
```

On-policy rounds record the learned-model MPPI itself (`--policies mppi --model-path
...`) so the model sees the states the planner reaches; retrain on all the data and use
a new `--seed-start` each round. One round with a single model made things worse in our
first test (74% to 49% nominal), so compare against the seed-to-seed spread before
drawing conclusions.

### Multi-step loss (PyTorch)

The proposal trains dynamics with a multi-step loss: from a true start state the model
predicts H steps ahead on its own predictions and is penalized at every step. That
targets the errors MPPI exploits, which pile up over its 14-step plans. One-step training
(the scikit-learn default) never sees them. `--trainer multistep` does this in PyTorch
with the same network, starting at one step and lengthening to `--train-horizon` over
the first epochs. It saves the same file format, so `--seeds`, ensembles, evaluate and
benchmark work unchanged, and planning still needs no PyTorch.

```bash
pip install torch
python -m scripts.train_state_dynamics --trainer multistep --seeds 0 1 2 \
  --data results/panda_lift/data/lift_state.h5 results/panda_lift/data/lift_state_offset.h5 \
  --output results/panda_lift/models/ms.npz
```

`--device auto` uses an NVIDIA GPU when there is one and the CPU otherwise (`--device mps`
for Apple GPUs; for a network this small the CPU is usually as fast).

The rollout length `--train-horizon` (default 5) matters. First test, same data, first
20 held-out seeds, one planner group:

| dynamics | nominal | mass 4× | final distance |
|---|---|---|---|
| analytical | 19/20 | 18/20 | 1.0 / 1.4 cm |
| learned, one-step | 14/20 | 13/20 | 4.3 cm |
| learned, multi-step H=14 | 5/20 | 1/20 | 8–10 cm |
| learned, multi-step H=5 | 19/20 | 17/20 | 2.6 / 1.7 cm |

H=14 had the best 14-step position error but planned worst: squared error over long
rollouts rewards predicting the average of uncertain outcomes, so a grasp 2–3 cm off
center that sometimes holds looks like "the cube rises partway", and MPPI hovers beside
the cube opening and closing the gripper. H=5 keeps grasp outcomes sharp. Confirm with
the full benchmark before relying on these 20-seed numbers.

## Method 2: MPPI with a learned world model and the ensemble penalty

Plans from camera images, with no object poses at test time. At every step the two 84×84
cameras (agentview and eye-in-hand) go through frozen DINOv2 (ViT-S/14, patch features
averaged on a 4×4 grid, PCA to 256 per camera). An encoder head, fit with simulator labels
(training only), maps them and proprioception to the object's offset from the gripper and
the grasp. Three dynamics models (training seeds 0, 1, 2, multi-step loss, 60 epochs) roll
each candidate out, and the baseline's MPPI and task cost score them, averaged over the
three models plus the ensemble penalty: 30 times their disagreement about where the
object and end effector go. The goal is read from a goal image rendered by setting the
simulator to the goal state (`envs/*/goal.py`), in a separate process (see
`world_model.dino_features.render_goal_isolated`).

| | Panda Lift | PickPlaceCan |
|---|---|---|
| run script | `scripts/lift_method2.sh` | `scripts/pick_can_method2.sh` |
| model | `results/panda_lift/models/dino_state60_avg` | `results/pick_place_can/models/dino_state60_mlp` |
| encoder head | linear (ridge) | small neural network (`--head mlp`) |
| extra settings | none | `--model-kwarg smooth=0.7 align_radius=0.01` |
| held-out benchmark (900 episodes) | 789/900 (baseline 798/900) | 673/900 (baseline 840/900) |

PickPlaceCan also needs two built-in changes: a free can moves in the predictions only
when the end effector is within 5 cm of it (`CAN_CONTACT_RADIUS_M` in
`world_model/state_model.py`; without it MPPI chased predicted drift of a can nobody
touched), and the goal image shows the can settled at the center of its compartment.

```bash
pip install torch timm h5py scikit-learn
# Everything, each step skipped when its output exists (the Lift models are in the repo)
bash scripts/lift_method2.sh 2>&1 | tee results/lift_method2.log
bash scripts/pick_can_method2.sh 2>&1 | tee results/pick_can_method2.log

# A few episodes with videos
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env panda_lift --policy mppi --episodes 3 \
  --model-path results/panda_lift/models/dino_state60_avg --uncertainty-weight 30 \
  --video-dir results/panda_lift/videos_method2
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env pick_place_can --policy mppi --episodes 3 \
  --model-path results/pick_place_can/models/dino_state60_mlp --uncertainty-weight 30 \
  --model-kwarg smooth=0.7 align_radius=0.01 --video-dir results/pick_place_can/videos_method2
```

The scripts run on macOS and Linux. `scripts/platform.sh` detects which one and sets:

| | macOS | Linux |
|---|---|---|
| `MUJOCO_GL` (offscreen rendering) | `cgl` | `egl` (`osmesa` if libEGL is missing) |
| keeps the machine awake with | `caffeinate` | `systemd-inhibit` |
| DINOv2 and training device | Apple GPU | NVIDIA GPU (CUDA), else CPU |

It also sets `OPENBLAS_NUM_THREADS=1`, without which the benchmark workers hang. Python
comes from the active virtualenv, else `python`, else `python3`. Override any of these, for
example `PYTHON=/path/to/venv/bin/python MUJOCO_GL=osmesa KEEP_AWAKE=0 bash scripts/lift_method2.sh`.
When running the Python commands directly, set `MUJOCO_GL` and `OPENBLAS_NUM_THREADS`
yourself. Policy time is about 185 ms median on an Apple GPU, so method 2 does not meet
the 50 ms control period.

### Ablations and analysis

- Ablation (a), learned dynamics on ground-truth state: pass the dynamics file itself,
  `--model-path results/<env>/models/ms60.npz` (the ensemble) or `ms60_s<seed>.npz` (one
  model), to evaluate or benchmark.
- Ablation (b), with versus without the ensemble penalty: `--uncertainty-weight 0` keeps
  the three models' average cost without the penalty.
- Ensemble penalty sweep on PickPlaceCan, development seeds 800–823 only (never the
  held-out seeds), penalties 0, 30, 60 and 100:
  `python -m scripts.penalty_sweep_can 2>&1 | tee results/pick_place_can/penalty_sweep.log`
- Where PickPlaceCan failures happen (never left the start bin, lost on the way, near the
  goal), from a finished benchmark's `episodes.csv`:
  `python -m scripts.failure_breakdown results/pick_place_can/bench_full_dino_state60_mlp`
