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
