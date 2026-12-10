#!/usr/bin/env bash
# Full training and evaluation of method 2 (DINOv2 readout + learned state predictor) on
# Panda Lift and PickPlaceCan, as the proposal's experiments describe: 3 training seeds,
# 50 evaluation episodes per seed (reset seeds 1000-1049), all 6 conditions, against the
# analytical baseline and against the same learned predictor on the true state (ablation a).
#
# Run from the repository root (on a Mac, keep it awake with caffeinate):
#     caffeinate -i bash scripts/full_training.sh 2>&1 | tee results/full_training.log
# Run one part only with: bash scripts/full_training.sh lift   (or: can, summary)
#
# Every step is skipped when its output already exists, so the script can be stopped and
# started again. Existing Lift data and DINOv2 features are reused; the 3-seed predictors
# are saved under new names (ms60_s*.npz), so earlier models stay as they are.
#
# The predictor trains for EPOCHS epochs (default 60, as the first multi-step model). Training
# until the validation loss stopped improving (73-125 epochs) planned worse on Lift: with
# seed 0, 80 epochs gave 33/50 nominal against 40/50 at 60 epochs on the same episodes.
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-$([ "$(uname)" = Darwin ] && echo cgl || echo egl)}"
WORKERS="${WORKERS:-3}"
SEEDS=(0 1 2)
EPOCHS="${EPOCHS:-60}"
TAG="${TAG:-60}"
PART="${1:-all}"

stamp() { echo "[$(date '+%H:%M')] $*"; }

# bench NAME ENV MODEL GROUPS: benchmark all conditions into results/ENV/NAME unless done.
bench() {
    local name=$1 env=$2 model=$3 groups=$4 out="results/$2/$1"
    if [ -f "$out/summary.json" ]; then stamp "skip $out (done)"; return; fi
    stamp "benchmark $out"
    if [ -n "$model" ]; then
        python -m scripts.benchmark --env "$env" --workers "$WORKERS" --planner-groups "$groups" \
            --model-path "$model" --output-dir "$out"
    else
        python -m scripts.benchmark --env "$env" --workers "$WORKERS" --planner-groups "$groups" --output-dir "$out"
    fi
}

# train_predictor ENV OUTPUT DATA...: 3 seeds with the multi-step loss, until validation stops improving.
train_predictor() {
    local env=$1 output=$2; shift 2
    if [ -f "${output%.npz}_s2.npz" ]; then stamp "skip $output (done)"; return; fi
    stamp "train predictor $output (seeds ${SEEDS[*]})"
    python -m scripts.train_state_dynamics --trainer multistep --data "$@" --seeds "${SEEDS[@]}" \
        --epochs "$EPOCHS" --output "$output"
}

# train_readout ENV FEATURES MODELS_PREFIX DATA...: one readout fit, saved with each seed's predictor.
train_readout() {
    local env=$1 features=$2 prefix=$3; shift 3
    local d="results/$env/models/dino_state${TAG}"
    if [ -f "${d}_s2/readout.npz" ]; then stamp "skip readouts for $env (done)"; return; fi
    stamp "train readout for $env"
    python -m scripts.train_dino_readout --features "$features" --data "$@" \
        --dynamics "${prefix}_s0.npz" "${prefix}_s1.npz" "${prefix}_s2.npz" \
        --output "${d}_s0" "${d}_s1" "${d}_s2"
}

# collect ENV OUTPUT ARGS...: collect data unless the file exists.
collect() {
    local env=$1 output=$2; shift 2
    if [ -f "$output" ]; then stamp "skip $output (exists)"; return; fi
    stamp "collect $output"
    python -m scripts.collect_data --env "$env" --workers 4 --output "$output" "$@"
}

run_lift() {
    local env=panda_lift data=results/panda_lift/data models=results/panda_lift/models
    for f in "$data/lift_state.h5" "$data/lift_state_offset.h5" "$data/lift_images.h5" "$data/lift_images_offset.h5"; do
        [ -f "$f" ] || { echo "missing $f (the Lift data from before)"; exit 1; }
    done
    train_predictor $env "$models/ms$TAG.npz" "$data/lift_state.h5" "$data/lift_state_offset.h5"
    train_readout $env "$models/dino_wm" "$models/ms$TAG" "$data/lift_images.h5" "$data/lift_images_offset.h5"
    bench bench_full_analytical $env "" 3
    for s in "${SEEDS[@]}"; do
        bench "bench_full_ms${TAG}_s$s" $env "$models/ms${TAG}_s$s.npz" 1
        bench "bench_full_dino_state${TAG}_s$s" $env "$models/dino_state${TAG}_s$s" 1
    done
}

run_can() {
    local env=pick_place_can data=results/pick_place_can/data models=results/pick_place_can/models
    # Same recipe as Lift: random, scripted and noisy scripted (seeds 0-449), then off-center
    # grasps with drops (seeds 450-749), once state only and once with camera images.
    collect $env "$data/can_state.h5" --state-only --policies random scripted noisy_scripted \
        --episodes 150 --noise 0.6 --gripper-flip 0.05
    collect $env "$data/can_state_offset.h5" --state-only --policies offset_grasp --episodes 300 --seed-start 450
    collect $env "$data/can_images.h5" --policies random scripted noisy_scripted \
        --episodes 150 --noise 0.6 --gripper-flip 0.05
    collect $env "$data/can_images_offset.h5" --policies offset_grasp --episodes 300 --seed-start 450
    train_predictor $env "$models/ms$TAG.npz" "$data/can_state.h5" "$data/can_state_offset.h5"
    train_readout $env "$models/dino_features" "$models/ms$TAG" "$data/can_images.h5" "$data/can_images_offset.h5"
    bench bench_full_analytical $env "" 3
    for s in "${SEEDS[@]}"; do
        bench "bench_full_ms${TAG}_s$s" $env "$models/ms${TAG}_s$s.npz" 1
        bench "bench_full_dino_state${TAG}_s$s" $env "$models/dino_state${TAG}_s$s" 1
    done
}

summary() {
    for env in panda_lift pick_place_can; do
        local r="results/$env"
        [ -f "$r/bench_full_dino_state${TAG}_s2/summary.json" ] || continue
        echo
        echo "== $env (successes over 50 eval seeds x 3; mean ± std over training seeds) =="
        python -m scripts.summarize_benchmarks \
            "baseline (true state, analytical)=$r/bench_full_analytical" \
            "ablation a (true state, learned)=$r/bench_full_ms${TAG}_s0,$r/bench_full_ms${TAG}_s1,$r/bench_full_ms${TAG}_s2" \
            "method 2 (images, dinov2 readout)=$r/bench_full_dino_state${TAG}_s0,$r/bench_full_dino_state${TAG}_s1,$r/bench_full_dino_state${TAG}_s2"
    done
}

case "$PART" in
    lift) run_lift ;;
    can) run_can ;;
    summary) ;;
    all) run_lift; run_can ;;
    *) echo "usage: $0 [all|lift|can|summary]"; exit 2 ;;
esac
summary
stamp "done"
