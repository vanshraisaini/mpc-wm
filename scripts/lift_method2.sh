#!/usr/bin/env bash
# Method 2 on Panda Lift: MPPI with the learned world model and the ensemble penalty.
# Pixels and proprioception only at test time: two 84x84 cameras (agentview, eye-in-hand)
# go through frozen DINOv2 and a linear encoder head to the cube offset and grasp, an
# ensemble of 3 dynamics models (training seeds 0, 1, 2, multi-step loss, 60 epochs) rolls
# the candidates out, and the baseline's MPPI and cost (1) score them with the ensemble
# penalty (weight 30, chosen on development seeds 800-823).
#
# The trained models are in the repository (results/panda_lift/models/ms60*.npz and
# dino_state60_avg/), so steps 1-3 are skipped unless you delete them.
#
# Run from the repository root, on macOS or Linux:
#     bash scripts/lift_method2.sh 2>&1 | tee results/lift_method2.log
# scripts/platform.sh detects the OS, picks Python and the MuJoCo renderer, and keeps the
# machine from sleeping (caffeinate on macOS, systemd-inhibit on Linux). On a laptop, keep
# the lid open. Override with PYTHON=..., MUJOCO_GL=..., KEEP_AWAKE=0.
#
# Steps, each skipped when its output exists, so the script can be stopped and restarted:
#   1. record 750 episodes x 200 steps, once state only and once with both cameras
#   2. train the 3 dynamics models on the state recordings
#   3. encode the images with frozen DINOv2 and fit the encoder head
#   4. benchmark the analytical baseline and method 2 on the 50 held-out seeds x 3 planner
#      groups, all 6 conditions (900 episodes each)
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/platform.sh" "$@"
WORKERS="${WORKERS:-3}"
PENALTY="${PENALTY:-30}"
# Where data, models and benchmarks go; set RESULTS=results/linux to train from scratch
# without touching the models committed under results/.
RESULTS="${RESULTS:-results}"
ENV=panda_lift
DATA=$RESULTS/$ENV/data
MODELS=$RESULTS/$ENV/models
READOUT="$MODELS/dino_state60_avg"

stamp() { echo "[$(date '+%H:%M')] $*"; }

collect() {
    local output=$1; shift
    if [ -f "$output" ]; then stamp "skip $output (exists)"; return; fi
    stamp "collect $output"
    "$PYTHON" -m scripts.collect_data --env $ENV --workers 4 --output "$output" "$@"
}

bench() {
    local name=$1; shift
    local out="$RESULTS/$ENV/$name"
    if [ -f "$out/summary.json" ]; then stamp "skip $out (done)"; return; fi
    stamp "benchmark $out"
    "$PYTHON" -m scripts.benchmark --env $ENV --workers "$WORKERS" --output-dir "$out" "$@"
}

# 1. Data: random, scripted and noisy scripted (seeds 0-449), then off-center grasps that
# miss, slip and drop the cube (seeds 450-749).
if [ ! -f "$MODELS/ms60.npz" ]; then
    collect "$DATA/lift_state.h5" --state-only --policies random scripted noisy_scripted \
        --episodes 150 --noise 0.6 --gripper-flip 0.05
    collect "$DATA/lift_state_offset.h5" --state-only --policies offset_grasp --episodes 300 --seed-start 450
fi
if [ ! -f "$READOUT/readout.npz" ]; then
    collect "$DATA/lift_images.h5" --policies random scripted noisy_scripted \
        --episodes 150 --noise 0.6 --gripper-flip 0.05
    collect "$DATA/lift_images_offset.h5" --policies offset_grasp --episodes 300 --seed-start 450
fi

# 2. Three dynamics models, 60 epochs each; ms60.npz holds all three for the ensemble penalty.
if [ -f "$MODELS/ms60.npz" ]; then stamp "skip $MODELS/ms60.npz (done)"; else
    stamp "train dynamics models (seeds 0 1 2, 60 epochs)"
    "$PYTHON" -m scripts.train_state_dynamics --trainer multistep \
        --data "$DATA/lift_state.h5" "$DATA/lift_state_offset.h5" \
        --seeds 0 1 2 --epochs 60 --output "$MODELS/ms60.npz"
fi

# 3. DINOv2 features (encoded on the first run, cached in dino_wm/) and the linear encoder head.
if [ -f "$READOUT/readout.npz" ]; then stamp "skip encoder head (done)"; else
    stamp "encode images and fit the encoder head"
    "$PYTHON" -m scripts.train_dino_readout --features "$MODELS/dino_wm" \
        --data "$DATA/lift_images.h5" "$DATA/lift_images_offset.h5" \
        --dynamics "$MODELS/ms60.npz" --output "$READOUT"
fi

# 4. Benchmarks: 50 held-out seeds x 3 planner groups x 6 conditions.
bench bench_full_analytical
bench bench_full_dino_state60_avg --model-path "$READOUT" --uncertainty-weight "$PENALTY"

"$PYTHON" -m scripts.summarize_benchmarks \
    "baseline (true state, analytical)=$RESULTS/$ENV/bench_full_analytical" \
    "method 2 (pixels, 3 dynamics models, ensemble penalty $PENALTY)=$RESULTS/$ENV/bench_full_dino_state60_avg"
stamp "done"
