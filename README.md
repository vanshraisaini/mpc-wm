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
