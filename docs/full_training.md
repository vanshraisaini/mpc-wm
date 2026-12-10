# Method 2 on Panda Lift and PickPlaceCan, fully trained

Method 2 is the DINOv2 state planner in running_baseline.md ("DINOv2 state planner").

## PickPlaceCan

The same planner runs on PickPlaceCan, with the can in place of the cube. `CanEnv` takes
`image_cameras` and returns images and proprioception like `LiftEnv`, the goal image is
the can released in its compartment (`envs/pick_place_can/goal.py`), and the benchmark
has the same six conditions (can mass 0.5x, 2x, 4x and friction 0.5x, 2x). The learned
state model has the same inputs and outputs as for Lift; `LearnedCanModel` scores its
rollouts with the PickPlaceCan baseline's own task cost, so only the dynamics differ
from the baseline. Collect with `--env pick_place_can` (400-step episodes; the off-center
grasp policy also carries the can over the bin walls and sometimes drops it). The readout
trainer encodes the images with DINOv2 itself when `--features` holds no `features.h5`.

## Full training and evaluation (3 training seeds, all conditions)

`scripts/full_training.sh` runs the proposal's protocol for method 2 on both environments:
the predictor trained with 3 seeds until validation stops improving, one readout saved
with each seed's predictor, and benchmarks over the 50 held-out reset seeds and all six
conditions for the analytical baseline (3 planner groups), the learned predictor on the
true state (ablation a, one planner group per training seed) and method 2 (likewise).
It collects the PickPlaceCan data first if it is missing, skips every step whose output
exists, and ends with a table from `scripts/summarize_benchmarks.py`.

```bash
caffeinate -i bash scripts/full_training.sh 2>&1 | tee results/full_training.log   # or: lift, can, summary
```
