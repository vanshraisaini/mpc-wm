# Running evaluate and the benchmark

Run every command from the repository root with a Python environment that has
the packages in `requirements.txt` (robosuite 1.5.2, MuJoCo 3.3.1). Activate it
first, for example `source venv/bin/activate`.

## Evaluate: quick check of one policy

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate \
  --env panda_lift --policy mppi --episodes 3 --seed 0 --planner-seed 0
```

- `--policy` can be `mppi`, `scripted`, or `random`.
- Add `--video-dir results/panda_lift/videos` to save one MP4 per episode, and
  `--camera` to pick the view. On a headless Linux machine, set `MUJOCO_GL=egl`
  if rendering fails.
- It prints success, final distance, and planning time per episode, then a summary.

## Benchmark: held-out MPPI results to report

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -u -m scripts.benchmark \
  --env panda_lift --workers 6
```

- Runs 900 episodes: 50 held-out seeds (1000–1049), 3 planner seed groups, and
  6 conditions (nominal, cube mass, and cube friction changes).
- Writes `episodes.csv`, `summary.json`, `config.json`, and `planning_times.npz`
  to `results/<env>/mppi-benchmark`, or to `--output-dir`.
- For a short smoke run, add `--episodes 1 --planner-groups 1 --output-dir /tmp/smoke`.

## Tune MPPI on development seeds

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.sweep_mppi --env panda_lift --seeds 0-20 \
  --set horizon=20 --model grasp_radius=0.01
```

- `--set` overrides `MPPIConfig` fields and `--model` overrides cost-model arguments.
- Keep tuning seeds apart from the benchmark's held-out seeds 1000–1049.

