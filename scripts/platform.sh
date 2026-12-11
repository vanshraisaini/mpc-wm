# Platform setup shared by the run scripts (lift_method2.sh, pick_can_method2.sh).
# Source it right after `set -euo pipefail`, passing the script's arguments:
#     source "$(dirname "${BASH_SOURCE[0]}")/platform.sh" "$@"
#
# It detects macOS or Linux and sets, unless you already set them:
#   PYTHON                interpreter: the active virtualenv's, else python, else python3
#   MUJOCO_GL             offscreen rendering: cgl on macOS; egl on Linux (osmesa without libEGL)
#   OPENBLAS_NUM_THREADS  1, or the parallel benchmark workers hang
# and keeps the machine awake for the whole run by restarting the script under caffeinate
# (macOS) or systemd-inhibit (Linux) when either exists. KEEP_AWAKE=0 turns that off.
# Torch picks its device itself (CUDA, then Apple GPU, then CPU; see --device).

case "$(uname -s)" in
    Darwin) PLATFORM=mac ;;
    Linux) PLATFORM=linux ;;
    *) echo "Unsupported platform $(uname -s): these scripts run on macOS and Linux" >&2; exit 1 ;;
esac

# Keep awake: restart this script once under the platform's sleep blocker.
if [ "${KEEP_AWAKE:-1}" = 1 ] && [ -z "${_MPC_WM_AWAKE:-}" ]; then
    if [ "$PLATFORM" = mac ] && command -v caffeinate >/dev/null; then
        export _MPC_WM_AWAKE=caffeinate
        exec caffeinate -i "$BASH" "$0" "$@"
    elif [ "$PLATFORM" = linux ] && command -v systemd-inhibit >/dev/null \
            && systemd-inhibit --what=idle:sleep --who=mpc-wm --why=check true 2>/dev/null; then
        export _MPC_WM_AWAKE=systemd-inhibit
        exec systemd-inhibit --what=idle:sleep --who=mpc-wm --why="$(basename "$0") running" "$BASH" "$0" "$@"
    fi
fi

if [ -z "${PYTHON:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        PYTHON="$VIRTUAL_ENV/bin/python"
    elif command -v python >/dev/null; then
        PYTHON=python
    elif command -v python3 >/dev/null; then
        PYTHON=python3
    else
        echo "No Python found: activate the environment or set PYTHON=/path/to/python" >&2; exit 1
    fi
fi

if [ -z "${MUJOCO_GL:-}" ]; then
    if [ "$PLATFORM" = mac ]; then
        MUJOCO_GL=cgl
    elif ldconfig -p 2>/dev/null | grep -q 'libEGL\.so'; then
        MUJOCO_GL=egl
    else
        MUJOCO_GL=osmesa
    fi
fi
export PYTHON MUJOCO_GL
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

echo "[platform] $PLATFORM, python $("$PYTHON" -c 'import sys; print(sys.executable)'), MUJOCO_GL=$MUJOCO_GL," \
     "keep awake: ${_MPC_WM_AWAKE:-off}"
