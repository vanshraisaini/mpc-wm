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
