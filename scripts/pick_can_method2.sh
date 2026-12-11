#!/usr/bin/env bash
# Method 2 on PickPlaceCan: MPPI with the learned world model and the ensemble penalty.
# Same recipe as Panda Lift (scripts/lift_method2.sh): 3 dynamics models (training seeds
# 0, 1, 2, 60 epochs each) with the ensemble penalty (weight 30) and the frozen DINOv2
# encoder, planned with the baseline's MPPI and PickPlaceCan cost. Differences from Lift:
#   - the encoder head is a small neural network (--head mlp): the linear head left 2.8 cm
#     can error, the network 1.0 cm;
#   - smooth=0.7 smooths the free can's estimate between steps;
#   - align_radius=0.01 (baseline 0.02): the gripper descends only once within 1 cm of the
#     can horizontally, so it does not knock the can over;
#   - in world_model.state_model a free can moves in the predictions only when the end
#     effector is within 5 cm of it, and the goal image shows the can at the center of its
#     compartment (envs/pick_place_can/goal.py). Both are built in, not flags.
#
# Run from the repository root (on a Mac, keep it awake and the lid open):
#     caffeinate -i bash scripts/pick_can_method2.sh 2>&1 | tee results/pick_can_method2.log
#
# Steps, each skipped when its output exists, so the script can be stopped and restarted:
#   1. record 750 episodes x 400 steps, once state only and once with both cameras
#   2. train the 3 predictors on the state recordings
#   3. encode the images with frozen DINOv2 and fit the encoder head
#   4. quick check: 3 episodes with videos, so a broken setup shows before the long runs
#   5. benchmark the analytical baseline and method 2 on the 50 eval seeds x 3 planner
#      groups, all 6 conditions (900 episodes each)
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-$([ "$(uname)" = Darwin ] && echo cgl || echo egl)}"
WORKERS="${WORKERS:-3}"
PENALTY="${PENALTY:-30}"
KWARGS=(smooth=0.7 align_radius=0.01)
READOUT="$MODELS/dino_state60_mlp"
ENV=pick_place_can
DATA=results/$ENV/data
MODELS=results/$ENV/models

stamp() { echo "[$(date '+%H:%M')] $*"; }

collect() {
    local output=$1; shift
    if [ -f "$output" ]; then stamp "skip $output (exists)"; return; fi
    stamp "collect $output"
    python -m scripts.collect_data --env $ENV --workers 4 --output "$output" "$@"
}

bench() {
    local name=$1; shift
    local out="results/$ENV/$name"
    if [ -f "$out/summary.json" ]; then stamp "skip $out (done)"; return; fi
    stamp "benchmark $out"
    python -m scripts.benchmark --env $ENV --workers "$WORKERS" --output-dir "$out" "$@"
}

# 1. Data: random, scripted and noisy scripted (seeds 0-449), then off-center grasps with
# drops (seeds 450-749), as for Panda Lift.
collect "$DATA/can_state.h5" --state-only --policies random scripted noisy_scripted \
    --episodes 150 --noise 0.6 --gripper-flip 0.05
collect "$DATA/can_state_offset.h5" --state-only --policies offset_grasp --episodes 300 --seed-start 450
collect "$DATA/can_images.h5" --policies random scripted noisy_scripted \
    --episodes 150 --noise 0.6 --gripper-flip 0.05
collect "$DATA/can_images_offset.h5" --policies offset_grasp --episodes 300 --seed-start 450

# 2. Three predictors, 60 epochs each; ms60.npz holds all three for the ensemble penalty.
if [ -f "$MODELS/ms60.npz" ]; then stamp "skip $MODELS/ms60.npz (done)"; else
    stamp "train predictors (seeds 0 1 2, 60 epochs)"
    python -m scripts.train_state_dynamics --trainer multistep \
        --data "$DATA/can_state.h5" "$DATA/can_state_offset.h5" \
        --seeds 0 1 2 --epochs 60 --output "$MODELS/ms60.npz"
fi

# 3. DINOv2 features (encoded on the first run) and the encoder head.
if [ -f "$READOUT/readout.npz" ]; then stamp "skip encoder head (done)"; else
    stamp "encode images and fit the encoder head"
    python -m scripts.train_dino_readout --features "$MODELS/dino_features" --head mlp \
        --data "$DATA/can_images.h5" "$DATA/can_images_offset.h5" \
        --dynamics "$MODELS/ms60.npz" --output "$READOUT"
fi

# 4. Quick check on new starting spots (not training, not eval), with videos.
if [ -d "results/$ENV/videos_check" ]; then stamp "skip quick check (done)"; else
    stamp "quick check: 3 episodes with videos"
    python -m scripts.evaluate --env $ENV --policy mppi --episodes 3 --seed 800 \
        --model-path "$READOUT" --uncertainty-weight "$PENALTY" --model-kwarg "${KWARGS[@]}" \
        --video-dir "results/$ENV/videos_check"
fi

# 5. Benchmarks: 50 eval seeds x 3 planner groups x 6 conditions.
bench bench_full_analytical
bench bench_full_dino_state60_mlp --model-path "$READOUT" --uncertainty-weight "$PENALTY" --model-kwarg "${KWARGS[@]}"

python -m scripts.failure_breakdown "results/$ENV/bench_full_dino_state60_mlp"
python -m scripts.summarize_benchmarks \
    "baseline (true state, analytical)=results/$ENV/bench_full_analytical" \
    "method 2 (pixels, 3 dynamics models, ensemble penalty $PENALTY)=results/$ENV/bench_full_dino_state60_mlp"
stamp "done"
