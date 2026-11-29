#!/usr/bin/env bash
# Step 2: Collect synchronized passive RLDX-1 (RLWRLD/RLDX-1-FT-RC365) rollouts
# for Cross-VLA Zero-Shot Black-Box Transfer evaluation.
#
# Records exact synchronized video (obs_grid 768x256, stride=2), Subtask-SAFE
# recovery_observations, executed RoboCasa actions, RLDX MSAT SAFE features
# (4, 16, 1024), overlapping predicted action chunks (16 > 8 for exact official
# STAC-Single), and XR-1-schema causal observation_state_history (240-D).
#
# Usage (from the RoboCasa checkout):
#   bash scripts/run_rldx1_recovery_transfer6.sh --plan
#   bash scripts/run_rldx1_recovery_transfer6.sh --smoke          # 2/task = 12 rollouts
#   PILOT_GPUS="0 1" NUM_ROLLOUTS=20 bash scripts/run_rldx1_recovery_transfer6.sh
#
# Optional environment overrides:
#   PILOT_GPUS         Space-separated GPU indices (default: auto-detected)
#   EGL_GPU            Optional GPU index to pin MuJoCo EGL rendering across all shards
#                      (useful if one node GPU has a flaky EGL context while CUDA is healthy)
#   TRANSFER_TASKS     Space-separated composite tasks (default: 6 balanced tasks)
#   NUM_ROLLOUTS       Attempts per task (default: 20; --smoke forces 2)
#   SEED               Base official_rldx seed (default: 7; --smoke: 907)
#   VIDEO_FRAME_STRIDE Video frame stride (default: 2 = 10 fps)
#   PILOT_OUT_DIR      Resume into an existing run root under /gs/bs/.../safe/
#   RLDX_CLIENT_PY     Explicit client Python path (else auto-discovered)
#   UV_BIN             Explicit uv binary path (else auto-discovered)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

MODE="full"
if [[ $# -eq 1 && "$1" == "--plan" ]]; then
  MODE="plan"
elif [[ $# -eq 1 && "$1" == "--smoke" ]]; then
  MODE="smoke"
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash $0 [--plan | --smoke]" >&2
  exit 2
fi

if [[ -n "${TRANSFER_TASKS:-}" ]]; then
  read -r -a TASKS <<< "$TRANSFER_TASKS"
else
  # Validated 6-task balanced composite set (all 33%-48% natural RLDX-1 SR):
  # 4 strictly unseen by XR-1 Train-10 (StackBowlsCabinet, ScrubCuttingBoard,
  # WashLettuce, RinseSinkBasin) + 2 shared-task cross-policy controls (PreSoakPan, LoadDishwasher).
  TASKS=(
    StackBowlsCabinet
    ScrubCuttingBoard
    WashLettuce
    RinseSinkBasin
    PreSoakPan
    LoadDishwasher
  )
fi

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
RLDX_REPO="${RLDX_REPO:-/gs/fs/tga-shinoda/felid/RLDX-1}"
MODEL="${RLDX_MODEL_PATH:-RLWRLD/RLDX-1-FT-RC365}"
COLLECTOR="robocasa.recovery.safe.collect_atomic_rollouts"
CLIENT_PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# Auto-discover RLDX server runner: prefer prebuilt .venv/bin/python (fast, zero uv sync),
# else fall back to uv run python.
SERVER_PY="${RLDX_SERVER_PY:-}"
UV="${UV_BIN:-}"
if [[ -z "$SERVER_PY" && -x "$RLDX_REPO/.venv/bin/python" ]]; then
  SERVER_PY="$RLDX_REPO/.venv/bin/python"
fi
if [[ -z "$UV" ]]; then
  for cand in \
    "$(command -v uv 2>/dev/null || true)" \
    "$HOME/.local/bin/uv" \
    "$HOME/.cargo/bin/uv" \
    "$STORAGE/envs/robocasa_openpi/bin/uv" \
    "$STORAGE/envs/xiaomi_robotics_1_server/bin/uv" \
    "$STORAGE/bin/uv"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      UV="$cand"
      break
    fi
  done
fi

# Auto-discover client Python containing zmq + msgpack + imageio_ffmpeg + robocasa
# Prefer xiaomi_robotics_1_robocasa365 (battle-tested across 360/360 composite rollouts).
CLIENT="${RLDX_CLIENT_PY:-}"
if [[ -z "$CLIENT" ]]; then
  for cand in \
    "$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python" \
    "$STORAGE/envs/robocasa_openpi/bin/python" \
    "$RLDX_REPO/rldx/eval/sim/robocasa365/robocasa365_uv/.venv/bin/python" \
    "$(command -v python 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      if env PYTHONPATH="$CLIENT_PYTHONPATH" "$cand" -c \
        "import zmq, msgpack, imageio_ffmpeg, robocasa" >/dev/null 2>&1; then
        CLIENT="$cand"
        break
      fi
    fi
  done
fi
if [[ -z "$CLIENT" ]]; then
  echo "ERROR: Could not find a client Python with zmq, msgpack, imageio_ffmpeg, and robocasa." >&2
  echo "Set RLDX_CLIENT_PY=/path/to/python or install pyzmq/msgpack in your client env." >&2
  exit 1
fi

if [[ "$MODE" == "smoke" ]]; then
  NUM_ROLLOUTS="${NUM_ROLLOUTS:-2}"
  SEED="${SEED:-907}"
  VIDEO_FRAME_STRIDE="${VIDEO_FRAME_STRIDE:-2}"
else
  NUM_ROLLOUTS="${NUM_ROLLOUTS:-20}"
  SEED="${SEED:-7}"
  VIDEO_FRAME_STRIDE="${VIDEO_FRAME_STRIDE:-2}"
fi

COMMON_ARGS=(
  --num-rollouts "$NUM_ROLLOUTS"
  --seed "$SEED"
  --seed-protocol official_rldx
  --split target
  --policy-module robocasa.recovery.rldx_zmq_policy:make_policy
  --model-family rldx1
  --policy-name RLDX-1-FT-RC365
  --checkpoint "$MODEL"
  --policy-config '{"embodiment_tag":"GENERAL_EMBODIMENT"}'
  --host 127.0.0.1
  --replan-steps 8
  --record-actions
  --record-safe-features
  --record-videos
  --record-subtask-trace
  --video-camera-name obs_grid
  --video-width 768
  --video-height 256
  --video-fps 20
  --video-frame-stride "$VIDEO_FRAME_STRIDE"
  --no-continue-on-error
)

if [[ "$MODE" == "plan" ]]; then
  exec env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" -m "$COLLECTOR" \
    --tasks "${TASKS[@]}" "${COMMON_ARGS[@]}" --output-dir planned --dry-run
fi

export HF_HOME="$STORAGE/hf_home"
export TRANSFORMERS_CACHE="$STORAGE/hf_home/transformers"
export UV_CACHE_DIR="$STORAGE/uv_cache"
export UV_LINK_MODE=copy
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0 NO_ALBUMENTATIONS_UPDATE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUDA_DEVICE_ORDER=PCI_BUS_ID

if [[ -z "$SERVER_PY" && ( -z "$UV" || ! -x "$UV" ) ]]; then
  echo "ERROR: Neither $RLDX_REPO/.venv/bin/python nor uv binary found; set RLDX_SERVER_PY or UV_BIN." >&2
  exit 1
fi
test -f "$RLDX_REPO/rldx/eval/run_rldx_server.py" || {
  echo "ERROR: Missing RLDX server entrypoint at $RLDX_REPO/rldx/eval/run_rldx_server.py" >&2
  exit 1
}
test -f "$REPO/robocasa/models/assets/fixtures/windows/Window047/model.xml" || {
  echo "Missing MuJoCo assets in $REPO/robocasa/models/assets (symlink from main checkout first)." >&2
  exit 1
}
"$CLIENT" -c 'import imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()'

# Resolve GPU list
GPUS=()
if [[ -n "${PILOT_GPUS:-}" ]]; then
  read -r -a GPUS <<< "$PILOT_GPUS"
else
  mask="${CUDA_VISIBLE_DEVICES-}"
  if [[ -n "$mask" ]]; then
    IFS=',' read -r -a raw_devs <<< "$mask"
    for d in "${raw_devs[@]}"; do
      if [[ "$d" == GPU-* ]]; then
        GPUS+=("$(nvidia-smi -i "$d" --query-gpu=index --format=csv,noheader)")
      else
        GPUS+=("$d")
      fi
    done
  else
    mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
  fi
fi
if [[ "${#GPUS[@]}" -eq 0 ]]; then
  echo "No GPUs detected." >&2
  exit 1
fi
for g in "${GPUS[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] || { echo "Expected numeric GPU index, got '$g'." >&2; exit 1; }
done

NUM_SHARDS="${#GPUS[@]}"
if (( NUM_SHARDS > ${#TASKS[@]} )); then
  NUM_SHARDS="${#TASKS[@]}"
fi

LOGDIR="$STORAGE/robocasa_logs/eval"
PARENT="$STORAGE/robocasa_rollouts/safe"
mkdir -p "$LOGDIR" "$PARENT"

RESUME_FLAG=()
if [[ -n "${PILOT_OUT_DIR:-}" ]]; then
  OUT_ROOT="$PILOT_OUT_DIR"
  mkdir -p "$OUT_ROOT"
  RESUME_FLAG=(--resume)
else
  PREFIX="rldx1_recovery_transfer6_${MODE}_$(date +%Y%m%d_%H%M%S)"
  OUT_ROOT="$PARENT/$PREFIX"
  mkdir -p "$OUT_ROOT"
fi
TAG="${OUT_ROOT##*/}"
MASTER_LOG="$LOGDIR/${TAG}_master.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "=== RLDX-1 Cross-VLA Transfer Collector ($MODE) ==="
echo "Run root:  $OUT_ROOT"
echo "Code:      $(git rev-parse --short HEAD) ($REPO)"
echo "RLDX repo: $(git -C "$RLDX_REPO" rev-parse --short HEAD) ($RLDX_REPO)"
echo "Client py: $CLIENT"
echo "Server py: ${SERVER_PY:-uv:$UV}"
echo "Tasks:     ${#TASKS[@]} (${TASKS[*]})"
echo "GPUs:      ${GPUS[*]:0:$NUM_SHARDS} (shards=$NUM_SHARDS)"
echo "Rollouts:  $NUM_ROLLOUTS/task, seed=$SEED, replan=8, video_stride=$VIDEO_FRAME_STRIDE"
echo "Resume:    ${RESUME_FLAG[*]:-no}"

echo "=== Preflight RLDX policy + cross-VLA unit tests ==="
env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" -m unittest discover -s "$REPO/tests" -p "test_safe_rldx_policy.py" -v
env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" -m unittest discover -s "$REPO/tests" -p "test_long_horizon_cross_vla_rldx1.py" -v

SERVER_PIDS=()
WORKER_PIDS=()
cleanup() {
  for pid in "${WORKER_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${SERVER_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Allocate distinct free localhost ports inside the RLDX port family (20100..20199)
mapfile -t SHARD_PORTS < <("$CLIENT" - "$NUM_SHARDS" <<'PY'
import socket, sys
n = int(sys.argv[1])
found = []
for port in range(20100, 20200):
    sk = socket.socket()
    try:
        sk.bind(("127.0.0.1", port))
        found.append(port)
    except OSError:
        pass
    finally:
        sk.close()
    if len(found) == n:
        break
if len(found) != n:
    raise RuntimeError(f"Could not find {n} free ports in 20100..20199")
for p in found:
    print(p)
PY
)

for ((s = 0; s < NUM_SHARDS; s++)); do
  gpu="${GPUS[$s]}"
  port="${SHARD_PORTS[$s]}"
  shard_dir="$OUT_ROOT/shard${s}"
  mkdir -p "$shard_dir"
  server_log="$LOGDIR/${TAG}_shard${s}_server.log"
  collector_log="$LOGDIR/${TAG}_shard${s}_collector.log"

  shard_tasks=()
  for ((t = s; t < ${#TASKS[@]}; t += NUM_SHARDS)); do
    shard_tasks+=("${TASKS[$t]}")
  done
  egl_gpu="${EGL_GPU:-$gpu}"
  echo "Shard $s: server_GPU=$gpu egl_GPU=$egl_gpu port=$port tasks=(${shard_tasks[*]}) dir=$shard_dir"

  (
    cd "$RLDX_REPO"
    if [[ -n "$SERVER_PY" ]]; then
      exec env CUDA_VISIBLE_DEVICES="$gpu" "$SERVER_PY" -u rldx/eval/run_rldx_server.py \
        --model-path "$MODEL" \
        --embodiment-tag GENERAL_EMBODIMENT \
        --host 127.0.0.1 \
        --port "$port" \
        --use-sim-policy-wrapper
    else
      exec env CUDA_VISIBLE_DEVICES="$gpu" "$UV" run python -u rldx/eval/run_rldx_server.py \
        --model-path "$MODEL" \
        --embodiment-tag GENERAL_EMBODIMENT \
        --host 127.0.0.1 \
        --port "$port" \
        --use-sim-policy-wrapper
    fi
  ) >"$server_log" 2>&1 &
  spid=$!
  SERVER_PIDS+=("$spid")

  (
    deadline=$((SECONDS + 1800))
    until env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" - "$port" <<'PY' >/dev/null 2>&1
import sys
from robocasa.recovery.rldx_zmq_policy import RLDXPolicyClient
c = RLDXPolicyClient(host="127.0.0.1", port=int(sys.argv[1]), timeout_ms=3000)
try:
    c.ping()
finally:
    c.close()
PY
    do
      if ! kill -0 "$spid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "Shard $s: RLDX server failed to become ready on port $port" >&2
        tail -40 "$server_log" >&2 || true
        exit 1
      fi
      sleep 5
    done
    echo "Shard $s: RLDX server ready on port $port"
    env PYTHONPATH="$CLIENT_PYTHONPATH" PYTHONFAULTHANDLER=1 CUDA_VISIBLE_DEVICES="$egl_gpu" MUJOCO_EGL_DEVICE_ID="$egl_gpu" \
      "$CLIENT" -u -m "$COLLECTOR" \
      --tasks "${shard_tasks[@]}" \
      "${COMMON_ARGS[@]}" \
      ${RESUME_FLAG[@]+"${RESUME_FLAG[@]}"} \
      --port "$port" \
      --output-dir "$shard_dir"
    env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" -m robocasa.recovery.safe.validate_atomic_dataset \
      --dataset-dir "$shard_dir"
    env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" -m scripts.xr1_lead_time.verify_recovery_recording \
      "$shard_dir" \
      --tasks "${shard_tasks[@]}" \
      --expected-per-task "$NUM_ROLLOUTS" \
      --stride "$VIDEO_FRAME_STRIDE" \
      --require-state-history
  ) >"$collector_log" 2>&1 &
  WORKER_PIDS+=("$!")
done

FAIL=0
for ((s = 0; s < NUM_SHARDS; s++)); do
  if ! wait "${WORKER_PIDS[$s]}"; then
    echo "FAIL: shard $s failed; inspect $LOGDIR/${TAG}_shard${s}_collector.log" >&2
    FAIL=1
  else
    echo "PASS: shard $s completed and verified"
  fi
done

for spid in "${SERVER_PIDS[@]}"; do
  kill "$spid" 2>/dev/null || true
done
wait "${SERVER_PIDS[@]}" 2>/dev/null || true
trap - EXIT

if (( FAIL != 0 )); then
  exit 1
fi

TAR_PATHS=()
for ((s = 0; s < NUM_SHARDS; s++)); do
  TAR_PATHS+=("shard${s}/manifest.jsonl" "shard${s}/summary.json" "shard${s}/subtasks")
done
tar -C "$OUT_ROOT" -czf "$OUT_ROOT/metadata_review.tar.gz" "${TAR_PATHS[@]}"
ls -lh "$OUT_ROOT/metadata_review.tar.gz"
echo "Metadata review bundle: $OUT_ROOT/metadata_review.tar.gz"
echo "All shards done: $OUT_ROOT"
