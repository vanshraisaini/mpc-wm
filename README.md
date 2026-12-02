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

With the environment from Setup activated, run either policy from the repository root.

```bash
python -m mpc_baseline.evaluate --policy random --episodes 3 --seed 0
python -m mpc_baseline.evaluate --policy scripted --episodes 3 --seed 0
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
