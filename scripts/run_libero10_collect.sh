#!/usr/bin/env bash
# 2-GPU sharded LIBERO-10 (LIBERO-Long) synchronized rollout collector & bundle builder.
#
# Usage:
#   # 2-minute 20-rollout smoke scout (2/task across all 10 LIBERO-10 tasks):
#   bash scripts/run_libero10_collect.sh --smoke
#
#   # Full official 500-rollout collection (50 official init states x 10 tasks):
#   bash scripts/run_libero10_collect.sh --model-family pi0
#
#   # Resume an interrupted run:
#   bash scripts/run_libero10_collect.sh --out-dir /gs/bs/tga-shinoda/felid/robocasa_rollouts/libero10/<run_name>
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STORAGE_BS="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
PROJECT_FS="${PROJECT_FS:-/gs/fs/tga-shinoda/felid}"
LIBERO_PY="${LIBERO_PY:-$STORAGE_BS/envs/robocerebra-pi0/bin/python}"
LIBERO_ROOT="${LIBERO_ROOT:-$PROJECT_FS/RoboCerebra/LIBERO}"
LOG_ROOT="${ROBOCASA_LOG_ROOT:-$STORAGE_BS/robocasa_logs}/eval"
ROLLOUT_ROOT="${ROBOCASA_ROLLOUT_ROOT:-$STORAGE_BS/robocasa_rollouts}/libero10"

export HF_HOME="${HF_HOME:-$STORAGE_BS/hf_home}"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_ENABLED=0
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=false

MODEL_FAMILY="pi0"
CHECKPOINT=""
NUM_ROLLOUTS=""
REPLAN_STEPS=5
MAX_STEPS=520
VIDEO_STRIDE=1
GPUS_STR="0 1"
OUT_DIR=""
SMOKE=0
NO_COMPILE=0
WITH_SIGLIP=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --model-family) MODEL_FAMILY="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --num-rollouts) NUM_ROLLOUTS="$2"; shift 2 ;;
    --replan-steps) REPLAN_STEPS="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --video-stride) VIDEO_STRIDE="$2"; shift 2 ;;
    --gpus) GPUS_STR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --no-compile) NO_COMPILE=1; shift ;;
    --skip-siglip) WITH_SIGLIP=0; shift ;;
    --with-siglip) WITH_SIGLIP=1; shift ;;
    -h|--help)
      sed -n '1,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$NUM_ROLLOUTS" ]]; then
  if [[ "$SMOKE" -eq 1 ]]; then
    NUM_ROLLOUTS=2
  else
    NUM_ROLLOUTS=50
  fi
fi

TS="$(date +%Y%m%d_%H%M%S)"
if [[ -z "$OUT_DIR" ]]; then
  TAG="$( [[ "$SMOKE" -eq 1 ]] && echo "smoke" || echo "full500" )"
  OUT_DIR="$ROLLOUT_ROOT/libero10_${MODEL_FAMILY}_${TAG}_replan${REPLAN_STEPS}_${TS}"
fi

mkdir -p "$LOG_ROOT" "$OUT_DIR"

if [[ ! -x "$LIBERO_PY" ]]; then
  echo "ERROR: LIBERO Python not found or not executable: $LIBERO_PY" >&2
  exit 1
fi
if [[ ! -d "$LIBERO_ROOT/libero/libero/bddl_files" ]]; then
  echo "ERROR: LIBERO repo/bddl_files not found under: $LIBERO_ROOT" >&2
  exit 1
fi

read -r -a GPU_ARR <<< "$GPUS_STR"
N_GPUS="${#GPU_ARR[@]}"
if [[ "$N_GPUS" -lt 1 ]]; then
  echo "ERROR: --gpus must specify at least 1 GPU index" >&2
  exit 1
fi

COMMON_ARGS=(
  -u -m scripts.libero_long.collect_libero10_rollouts
  --mode collect
  --model-family "$MODEL_FAMILY"
  --libero-root "$LIBERO_ROOT"
  --num-rollouts "$NUM_ROLLOUTS"
  --replan-steps "$REPLAN_STEPS"
  --max-steps "$MAX_STEPS"
  --video-stride "$VIDEO_STRIDE"
  --resume
)
if [[ -n "$CHECKPOINT" ]]; then
  COMMON_ARGS+=(--checkpoint "$CHECKPOINT")
fi
if [[ "$NO_COMPILE" -eq 1 ]]; then
  COMMON_ARGS+=(--no-compile)
fi

RUN_NAME="$(basename "$OUT_DIR")"
echo "=== LIBERO-10 Rollout Collection ==="
echo "  Repo:          $REPO_ROOT"
echo "  Python:        $LIBERO_PY"
echo "  Model family:  $MODEL_FAMILY (${CHECKPOINT:-default})"
echo "  Rollouts/task: $NUM_ROLLOUTS (replan=$REPLAN_STEPS, max_steps=$MAX_STEPS, video_stride=$VIDEO_STRIDE)"
echo "  GPUs:          ${GPU_ARR[*]} ($N_GPUS shard(s))"
echo "  Output dir:    $OUT_DIR"
echo "  Log dir:       $LOG_ROOT"

PIDS=()
SHARD_LOGS=()

if [[ "$N_GPUS" -eq 1 ]]; then
  G0="${GPU_ARR[0]}"
  LOG0="$LOG_ROOT/${RUN_NAME}_shard0.log"
  SHARD_LOGS+=("$LOG0")
  CUDA_VISIBLE_DEVICES="$G0" "$LIBERO_PY" "${COMMON_ARGS[@]}" \
    --output-dir "$OUT_DIR/shard0" \
    --task-indices 0 1 2 3 4 5 6 7 8 9 \
    >"$LOG0" 2>&1 &
  PIDS+=("$!")
else
  # Partition 10 tasks evenly across N_GPUS shards (e.g., 2 GPUs -> 0..4 and 5..9)
  for ((si = 0; si < N_GPUS; si++)); do
    TASKS=()
    for ((ti = si; ti < 10; ti += N_GPUS)); do
      TASKS+=("$ti")
    done
    if [[ "${#TASKS[@]}" -eq 0 ]]; then
      continue
    fi
    GPU_ID="${GPU_ARR[$si]}"
    SLOG="$LOG_ROOT/${RUN_NAME}_shard${si}.log"
    SHARD_LOGS+=("$SLOG")
    echo "  Launching shard${si} on GPU ${GPU_ID}: tasks=(${TASKS[*]}) -> $SLOG"
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$LIBERO_PY" "${COMMON_ARGS[@]}" \
      --output-dir "$OUT_DIR/shard${si}" \
      --task-indices "${TASKS[@]}" \
      >"$SLOG" 2>&1 &
    PIDS+=("$!")
  done
fi

FAILED=0
for idx in "${!PIDS[@]}"; do
  pid="${PIDS[$idx]}"
  if ! wait "$pid"; then
    echo "ERROR: shard${idx} (PID $pid) failed! Tail of ${SHARD_LOGS[$idx]}:" >&2
    tail -n 40 "${SHARD_LOGS[$idx]}" >&2 || true
    FAILED=1
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "One or more shards failed; partial manifests preserved under $OUT_DIR (re-run with --out-dir $OUT_DIR to resume)." >&2
  exit 1
fi

echo "=== Building unified perception bundle ==="
BUNDLE_LOG="$LOG_ROOT/${RUN_NAME}_bundle.log"
BUNDLE_ARGS=(
  -u -m scripts.libero_long.collect_libero10_rollouts
  --mode build-bundle
  --run "$OUT_DIR"
  --bundle-dir "$OUT_DIR/bundle"
  --overwrite
)
if [[ "$WITH_SIGLIP" -eq 1 ]]; then
  BUNDLE_ARGS+=(--with-siglip)
fi

CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "$LIBERO_PY" "${BUNDLE_ARGS[@]}" 2>&1 | tee "$BUNDLE_LOG"
echo "=== DONE: $OUT_DIR/bundle ==="
