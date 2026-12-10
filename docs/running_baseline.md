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

## Latent world model on DINOv2 features (proposal section 3, DINO-WM style)

The main method: plan from camera images with no object poses at test time. Frozen
DINOv2 (ViT-S/14) encodes each camera image; its patch features are averaged into a
4×4 grid (keeps where things are) and PCA compresses each camera to 64 numbers; with
proprioception that is z. An MLP predicts the next z from z and the action (multi-step
loss, 5 steps), a cost head predicts cost (1) from z, and the same MPPI plans in z
towards z_goal, the encoding of the goal image (cube placed under the goal and lifted
in the simulator). Differences from DINO-WM (arXiv 2411.04983), all for real-time MPPI:
pooled patches + PCA instead of all 196 patches, an MLP instead of their 19M-parameter
transformer (their CEM planner takes about 53 s per call on an A6000), MPPI cost summed
over the horizon plus the cost head (proposal equation 3) instead of final-step distance
only. Like DINO-WM there is no decoder in training (their ablation found it hurt).

```bash
pip install torch timm
# 1. Image episodes with goal images (about 3 MB each)
OPENBLAS_NUM_THREADS=1 python -m scripts.collect_data --episodes 50 \
  --policies random scripted noisy_scripted offset_grasp --noise 0.6 --workers 6 \
  --output results/panda_lift/data/lift_images.h5
# 2. Encode with DINOv2 (cached in the model folder), fit PCA, train predictor and cost head
python -m scripts.train_latent_world_model --data results/panda_lift/data/lift_images.h5
# 3. Plan with it: pass the model folder
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env panda_lift --policy mppi --episodes 3 \
  --model-path results/panda_lift/models/dino_wm
OPENBLAS_NUM_THREADS=1 python -m scripts.benchmark --env panda_lift --workers 2 \
  --conditions nominal mass_4x --model-path results/panda_lift/models/dino_wm
```

The DINOv2 weights download from Hugging Face on first use. `--seeds 0 1 2` trains an
ensemble (`--uncertainty-weight` sets its penalty at planning time), `--dino-size 112`
encodes 4× faster at lower resolution, and `--device` picks cuda, mps or cpu. Training
prints how well the latent goal distance tracks the true cost and the cost head's R² on
held-back episodes: check both before benchmarking. Then check the predictor:

```bash
python -m scripts.diagnose_latent_model --model results/panda_lift/models/dino_wm
```

It rolls z forward 1, 5 and 14 steps on held-back episodes and compares the predicted
gripper position and z with predicting no change at all. Planning keeps predicted z
inside the range seen in training and the cost head inside the range of real costs: a
first model without these guards drove the arm 75–87 cm away from the cube, into states
the model had never seen, where it predicted near-zero cost.

Cost (3) weighs the latent goal distance against the cost head. On 8 development seeds
(5–12), goal weight 0.3 with cost weight 1 succeeded 4/8; 0.1 and 0.5 succeeded 1/8 each,
and goal weight 1 with cost weight 3 or 10 did not lift. A strong goal term makes the arm
hover in the goal image's pose without the cube (the arm dominates the image; the cube is
small); without it the arm wanders off. 0.3 / 1 is the default; override it with
`--model-kwarg goal_weight=0.5 cost_weight=1` in evaluate or benchmark.

`--model-kwarg goal_final=1` adds the latent goal distance only at the last step of the
horizon, as in DINO-WM's objective, instead of at every step. A probe showed z holds the
cube's position (0.7 cm) and the predictor imagines real lifts (5.4 cm predicted versus
6.4 cm true), yet planning hovered above the cube: summed over the horizon, the goal term
penalizes every step of going down to grasp, since the arm low at the cube looks unlike
the goal image.

The planner renders the goal image in a separate Python process. Rendering it in a
second simulator inside the planning process corrupted the episode's camera on macOS
(it returned noise from then on), so the planner saw garbage and every episode failed
the same way, while offline checks on recorded data looked fine.

## DINOv2 state planner: DINOv2 sees the cube, the learned state model plans

Probes showed that the DINOv2 latent holds the cube's position relative to the gripper
(0.7 cm median error) and the grasp (98%), and that the latent predictor imagines real
lifts, yet latent MPPI fumbled the grasp (12% on held-out seeds). This planner keeps the
DINOv2 features but reads them out into the two quantities only a camera can supply, the
cube's position and whether it is grasped, with a linear readout trained on simulator
labels (state is never used at test time). The gripper's position, opening and velocity
come from proprioception. The estimated state is planned with the learned multi-step
state model of ablation (a) through the same MPPI and cost (1), and the goal position is
read from the goal image the same way.

```bash
# Multi-step state dynamics (ablation a), if not trained yet
python -m scripts.train_state_dynamics --trainer multistep \
  --data results/panda_lift/data/lift_state.h5 results/panda_lift/data/lift_state_offset.h5 \
  --output results/panda_lift/models/ms.npz
# Readout on the cached DINOv2 features (same image data, same order as when encoded)
python -m scripts.train_dino_readout --features results/panda_lift/models/dino_wm \
  --data results/panda_lift/data/lift_images.h5 results/panda_lift/data/lift_images_offset.h5 \
  --dynamics results/panda_lift/models/ms.npz --output results/panda_lift/models/dino_state
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env panda_lift --policy mppi --episodes 3 \
  --model-path results/panda_lift/models/dino_state
```

### Which part of latent planning fails: predictor or latent goal cost

The latent planner (latent predictor plus cost (3)) reached 2/12 on development seeds
13–24, and the DINOv2 state planner (state dynamics plus cost (1)) 9/12. To separate the
two changes, `--model-kwarg state_cost=1` keeps the latent predictor but scores each
predicted z with cost (1): the gripper position is the proprioception part of z, and the
cube position is read out of z by a linear readout fit with simulator labels.

```bash
python -m scripts.train_z_readout --model results/panda_lift/models/dino_wm \
  --data results/panda_lift/data/lift_images.h5 results/panda_lift/data/lift_images_offset.h5
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate --env panda_lift --policy mppi --episodes 3 \
  --model-path results/panda_lift/models/dino_wm --model-kwarg state_cost=1
```

Close to 9/12 means the latent goal cost was the problem; close to 2/12 means the latent
predictor was.
