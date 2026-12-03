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

## Random-action viewer demo

```bash
python scripts/random_action.py
```

- Opens an on-screen robosuite viewer, so it needs a display.


## Documentation

- [Running evaluation and the benchmark](docs/running_baseline.md)
