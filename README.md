# mpc-wm

Model-predictive control (MPPI) for robot manipulation in [robosuite](https://robosuite.ai/)
(MuJoCo), first with a hand-written dynamics model, then with a learned world model that plans
from camera images.

<p align="center">
  <img src="docs/images/world_model_rollouts.gif" width="720"
       alt="The learned world model controlling the Panda from camera images: lifting a cube (left) and placing a can in a bin (right)">
  <br>
  <em>MPPI with the learned world model, from camera images only: Panda Lift (left) and PickPlaceCan (right).</em>
</p>

## Tasks

<p align="center">
  <img src="docs/images/tasks.png" width="640"
       alt="The two robosuite tasks: Panda Lift, where the gripper holds a red cube above a table, and PickPlaceCan, where a can is moved between two bins">
</p>

- **Panda Lift:** grasp the cube and hold its center within 2 cm of a target 10 cm above the
  table for 10 consecutive steps (200-step episodes).
- **PickPlaceCan:** carry the can into the target compartment of the other bin and withdraw
  the gripper (400-step episodes).

## Architecture

```
envs/            shared tasks: Panda Lift, PickPlaceCan (states, success, conditions)
mpc_baseline/    MPPI planner + analytical dynamics and task cost per env
world_model/     DINOv2 perception, learned dynamics ensemble, data collection
scripts/         evaluate, benchmark, collect data, train
```

<details>
<summary>Function call sequence for one benchmark run (Panda Lift baseline)</summary>
<p align="center">
  <img src="docs/mpc_call_sequence.png" width="800"
       alt="Sequence diagram: the benchmark CLI runs each condition, and each closed-loop MPPI episode calls plan, score_sequences, step and the success check for 200 control steps">
</p>
</details>

**Baseline.** At each control step (20 Hz), MPPI samples 1024 action sequences 14 steps long,
rolls them out through an analytical dynamics model fitted to the robot, scores each with the
task cost, and executes the cost-weighted first action. It reads the true simulator state.

<p align="center">
  <img src="docs/images/control_loop.png" width="560"
       alt="MPPI loop: measure state, sample actions, roll out and score, weight plans, apply first action, then measure the new state after one 50 ms step">
</p>

<p align="center">
  <img src="docs/images/baseline_pick_place_can.gif" width="400"
       alt="The analytical MPPI baseline carrying a can over the bin wall and placing it">
  <br>
  <em>Baseline on PickPlaceCan: grasp, lift over the wall, place, retreat.</em>
</p>

**Method 2 (world model).** Same MPPI and task cost, but no object state at test time:

<p align="center">
  <img src="docs/images/pipeline.png" width="560"
       alt="Pipeline: two RGB cameras and proprioception go through frozen DINOv2 and an encoder head to a state, which an ensemble of three dynamics models rolls out inside MPPI with a disagreement penalty">
</p>

- **Readout:** linear (Lift) or small MLP (Can), trained with simulator labels.
- **Dynamics:** 3 MLPs (seeds 0–2) with a 5-step multi-step loss, trained on state-only data.
- **Goal:** estimated by the same readout from a rendered goal image.

## Results

Held-out benchmark: 50 reset seeds × 3 planner seeds × 6 conditions = 900 episodes per method
(trained and run on macOS).

| | Panda Lift | PickPlaceCan |
|---|---|---|
| Baseline (true state, analytical model) | 798/900 (89%) | 840/900 (93%) |
| Method 2 (images, learned world model) | **789/900 (88%)** | **673/900 (75%)** |

Method 2 per condition:

| | nominal | mass 0.5× | mass 2× | mass 4× | friction 0.5× | friction 2× |
|---|---|---|---|---|---|---|
| Panda Lift | 132 | 127 | 128 | 133 | 132 | 137 |
| PickPlaceCan | 117 | 104 | 118 | 121 | 112 | 101 |

Out of 150 each. Method 2 plans in about 185 ms per step on an Apple GPU, above the 50 ms
control period; the baseline takes about 2 ms.

<p align="center">
  <img src="docs/images/success.png" width="560"
       alt="Bar charts of successes per condition for the baseline and method 2 on Panda Lift and PickPlaceCan">
  <br>
  <em>Success per condition, 150 trials per bar, with 95% Wilson intervals.</em>
</p>

**What made it work.** With ground-truth state on 24 development seeds, a single learned
model succeeds on 9, three models on 19, and three models with the disagreement penalty
on 24. Lower prediction error did not imply better planning: 300 extra training episodes
dropped PickPlaceCan from 19 to 9.

<p align="center">
  <img src="docs/images/ablations.png" width="560"
       alt="Ablation bar chart: single model 9 of 24, ensemble 19, ensemble with penalty 24 on Lift; on PickPlaceCan 15, 19, and 9 with extra baseline data">
</p>

## Setup

Requires Python 3.12 and `git` (robomimic is installed from GitHub).

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Documentation

- [Running the baseline, the world model and the benchmark](docs/running_baseline.md)
