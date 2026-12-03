#!/usr/bin/env bash
# Strictly Frozen Train-10 -> Fresh-384 (8 unseen tasks x 48 rollouts, seed=5100007)
# Out-of-Sample Confirmation Pipeline.
#
# Usage:
#   # Full GPU run (extracts kinematic/VLA features + Qwen3-VL-4B & Qwen3-VL-8B scores
#   # across 2 GPUs in parallel + runs strictly frozen Train-10 confirmation):
#   nohup bash scripts/run_fresh384_confirmation.sh \
#     >/gs/bs/tga-shinoda/felid/robocasa_logs/eval/fresh384_confirm_nohup.log 2>&1 &
#
#   # CPU-only quick run (kinematic/VLA features + No-VLM + Oracle + SOTA baselines;
#   # zero GPU contention while a live experiment is running!):
#   bash scripts/run_fresh384_confirmation.sh --cpu-only
#
# Fully resumable via OUT_DIR=/gs/bs/.../fresh384_confirmation_<ts>.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

CPU_ONLY=0
if [[ $# -eq 1 && "$1" == "--cpu-only" ]]; then
  CPU_ONLY=1
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash $0 [--cpu-only]" >&2
  exit 2
fi

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
SAFE_ROOT="$STORAGE/robocasa_rollouts/safe"
LOGDIR="$STORAGE/robocasa_logs/eval"
mkdir -p "$LOGDIR"

PY="${EVAL_PY:-$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python}"
XR1_EVAL="${XR1_EVAL_ROOT:-$SAFE_ROOT/xr1_benchmark18_eval_20261129_093142}"
P2B_DIR="${P2B_DIR:-$(ls -1dt "$SAFE_ROOT"/p2b_vlm_scaling_* 2>/dev/null | head -n 1 || true)}"

TRAIN_PILOT6="${PILOT6_RUN_DIR:-$SAFE_ROOT/xr1_recovery_pilot6_full_20261128_142543}"
TRAIN_BENCH12="${BENCH12_RUN_DIR:-$(ls -1dt "$SAFE_ROOT"/xr1_recovery_bench12new_full_* 2>/dev/null | head -n 1)}"
FRESH_6="${FRESH_6_DIR:-$SAFE_ROOT/xr1_timing_fresh_20261130_145725}"
FRESH_2="${FRESH_2_DIR:-$SAFE_ROOT/xr1_timing_fresh_missing2_20261203}"

QWEN4B_DIR="${QWEN3_VL_4B_DIR:-$STORAGE/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"
QWEN8B_DIR="${QWEN3_VL_8B_DIR:-$STORAGE/robocasa_checkpoints/vlm_scaling/qwen3_vl_8b}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$SAFE_ROOT/xr1_fresh384_confirmation_${TS}}"
mkdir -p "$OUT_DIR"
TAG="${OUT_DIR##*/}"
MASTER_LOG="$LOGDIR/${TAG}_master.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

export HF_HOME="$STORAGE/hf_home"
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0 NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "=== FRESH-384 FROZEN CONFIRMATION PIPELINE (cpu_only=$CPU_ONLY) ==="
echo "Repo:       $REPO ($(git rev-parse --short HEAD))"
echo "Train-10:   $XR1_EVAL/features"
echo "Fresh runs: $FRESH_6"
echo "            $FRESH_2"
echo "Out dir:    $OUT_DIR"

# 1. Extract kinematic + action + VLA SAFE features on Fresh-384 (CPU-fast, --skip-vision)
FEAT_DIR="$OUT_DIR/fresh_perception_features"
if [[ ! -f "$FEAT_DIR/perception_features.npz" || ! -f "$FEAT_DIR/perception_index.json" ]]; then
  echo "=== Step 1: Extracting Fresh-384 perception features (--skip-vision) ==="
  CUDA_VISIBLE_DEVICES="" "$PY" -u -m scripts.xr1_lead_time.extract_perception_features \
    --run "$FRESH_6" "$FRESH_2" \
    --output "$FEAT_DIR" \
    --skip-vision
else
  echo "=== Step 1: Reusing cached Fresh-384 perception features at $FEAT_DIR ==="
fi

TRAIN_VLM_ARGS=()
FRESH_VLM_ARGS=()

# 2. Extract Qwen3-VL-4B and Qwen3-VL-8B zero-shot destination scores on Fresh-384 (unless --cpu-only)
if (( CPU_ONLY == 0 )); then
  GPUS=()
  if [[ -n "${EVAL_GPUS:-}" ]]; then
    read -r -a GPUS <<< "$EVAL_GPUS"
  else
    mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
  fi
  echo "=== Step 2: Extracting VLM destination scores on Fresh-384 (GPUs: ${GPUS[*]}) ==="

  VLM_JOBS=()
  if [[ -f "$QWEN4B_DIR/config.json" ]]; then
    VLM_JOBS+=("qwen3_vl_4b_zs|$QWEN4B_DIR|$XR1_EVAL/vlm_zeroshot_all18|16")
  fi
  if [[ -f "$QWEN8B_DIR/config.json" && -n "$P2B_DIR" && -f "$P2B_DIR/qwen3_vl_8b/vlm_destination_scores.npz" ]]; then
    VLM_JOBS+=("qwen3_vl_8b|$QWEN8B_DIR|$P2B_DIR/qwen3_vl_8b|12")
  fi

  PIDS=()
  for i in "${!VLM_JOBS[@]}"; do
    IFS='|' read -r tag mdir tr_vdir bs <<< "${VLM_JOBS[$i]}"
    fr_vdir="$OUT_DIR/vlm_${tag}"
    TRAIN_VLM_ARGS+=("${tag}=${tr_vdir}")
    FRESH_VLM_ARGS+=("${tag}=${fr_vdir}")
    if [[ -f "$fr_vdir/vlm_destination_index.json" && -f "$fr_vdir/vlm_destination_scores.npz" ]]; then
      echo "  [cached] $tag -> $fr_vdir"
      continue
    fi
    gpu="${GPUS[$(( i % ${#GPUS[@]} ))]}"
    v_log="$LOGDIR/${TAG}_${tag}.log"
    echo "  [launch] $tag on GPU $gpu (batch_size=$bs, log=$v_log)"
    (
      export CUDA_VISIBLE_DEVICES="$gpu"
      "$PY" -u -m scripts.xr1_lead_time.extract_vlm_destinations \
        --run "$FRESH_6" "$FRESH_2" \
        --output "$fr_vdir" \
        --model-dir "$mdir" \
        --decision-stride 2 \
        --batch-size "$bs"
    ) >"$v_log" 2>&1 &
    PIDS+=("$!")
    # If only 1 GPU, run sequentially
    if (( ${#GPUS[@]} == 1 )); then
      wait "${PIDS[-1]}"
    fi
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
else
  # Reuse any already-extracted VLM folders if resuming in --cpu-only mode
  for pair in \
    "qwen3_vl_4b_zs|$XR1_EVAL/vlm_zeroshot_all18" \
    "qwen3_vl_8b|${P2B_DIR:-/nonexistent}/qwen3_vl_8b"; do
    IFS='|' read -r tag tr_vdir <<< "$pair"
    fr_vdir="$OUT_DIR/vlm_${tag}"
    if [[ -f "$fr_vdir/vlm_destination_scores.npz" && -f "$tr_vdir/vlm_destination_scores.npz" ]]; then
      TRAIN_VLM_ARGS+=("${tag}=${tr_vdir}")
      FRESH_VLM_ARGS+=("${tag}=${fr_vdir}")
    fi
  done
fi

echo "=== Step 3: Running Strictly Frozen Train-10 -> Fresh-384 Confirmation Evaluation ==="
EVAL_GPU_ENV=()
if (( CPU_ONLY == 1 )); then
  EVAL_GPU_ENV=(env CUDA_VISIBLE_DEVICES="")
else
  EVAL_GPU_ENV=(env CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}")
fi

CMD=(
  "${EVAL_GPU_ENV[@]}" "$PY" -u -m scripts.xr1_lead_time.eval_fresh384_confirmation
  --train-features "$XR1_EVAL/features"
  --fresh-features "$FEAT_DIR"
  --train-runs "$TRAIN_PILOT6" "$TRAIN_BENCH12"
  --fresh-runs "$FRESH_6" "$FRESH_2"
  --output-dir "$OUT_DIR"
)
if (( ${#TRAIN_VLM_ARGS[@]} > 0 )); then
  CMD+=(--train-vlm-spec "${TRAIN_VLM_ARGS[@]}" --fresh-vlm-spec "${FRESH_VLM_ARGS[@]}")
fi
"${CMD[@]}"

tar -C "$OUT_DIR" -czf "$OUT_DIR/fresh384_confirmation_summary.tar.gz" fresh384_confirmation_summary.json
ls -lh "$OUT_DIR/fresh384_confirmation_summary.tar.gz"
echo "=== FRESH-384 CONFIRMATION COMPLETE: $OUT_DIR ==="
