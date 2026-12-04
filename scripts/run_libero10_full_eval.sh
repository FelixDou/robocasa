#!/usr/bin/env bash
# End-to-end LIBERO-10 VLM Extraction (Qwen3-VL-4B & Qwen3-VL-8B + Direct VLM Judge)
# and Complete Benchmark Evaluation (Test-1, Test-2, all SOTA/SAFE/OOD baselines,
# Exact Closed-Loop Renewal & DP, and Bidirectional Cross-VLA pi05 <-> pi0 Transfer).
#
# Usage:
#   # Full evaluation on the overnight 20261204_overnight pi05 + pi0 runs (2 GPUs):
#   nohup bash scripts/run_libero10_full_eval.sh \
#     --tag 20261204_overnight --gpus "0 1" \
#     >/gs/bs/tga-shinoda/felid/robocasa_logs/eval/libero10_eval_20261204_master.log 2>&1 &
#
#   # Custom directories / single policy / resume an existing eval dir:
#   bash scripts/run_libero10_full_eval.sh \
#     --pi05-dir /gs/bs/.../libero10_pi05_20261204_overnight \
#     --pi0-dir  /gs/bs/.../libero10_pi0_20261204_overnight \
#     --out-dir  /gs/bs/.../eval_20261204_overnight
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STORAGE_BS="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
ROLLOUT_ROOT="${ROBOCASA_ROLLOUT_ROOT:-$STORAGE_BS/robocasa_rollouts}/libero10"
LOG_ROOT="${ROBOCASA_LOG_ROOT:-$STORAGE_BS/robocasa_logs}/eval"
mkdir -p "$LOG_ROOT"

EVAL_PY="${EVAL_PY:-$STORAGE_BS/envs/xiaomi_robotics_1_robocasa365/bin/python}"
LIBERO_PY="${LIBERO_PY:-$STORAGE_BS/envs/robocerebra-pi0/bin/python}"

QWEN4B_DIR="${QWEN3_VL_4B_DIR:-$STORAGE_BS/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"
QWEN8B_DIR="${QWEN3_VL_8B_DIR:-$STORAGE_BS/robocasa_checkpoints/vlm_scaling/qwen3_vl_8b}"
QWEN2B_DIR="${QWEN3_VL_2B_DIR:-$STORAGE_BS/robocasa_checkpoints/vlm_scaling/qwen3_vl_2b}"

export HF_HOME="${HF_HOME:-$STORAGE_BS/hf_home}"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_ENABLED=0
export NO_ALBUMENTATIONS_UPDATE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

TAG="20261204_overnight"
PI05_DIR=""
PI0_DIR=""
OUT_DIR=""
GPUS_STR="0 1"
DECISION_STRIDE=4
INCLUDE_2B=0
SKIP_VLM=0
SKIP_PASS1_SLICE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --pi05-dir) PI05_DIR="$2"; shift 2 ;;
    --pi0-dir) PI0_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --gpus) GPUS_STR="$2"; shift 2 ;;
    --decision-stride) DECISION_STRIDE="$2"; shift 2 ;;
    --include-2b) INCLUDE_2B=1; shift ;;
    --skip-vlm) SKIP_VLM=1; shift ;;
    --skip-pass1-slice) SKIP_PASS1_SLICE=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

PI05_DIR="${PI05_DIR:-$ROLLOUT_ROOT/libero10_pi05_${TAG}}"
PI0_DIR="${PI0_DIR:-$ROLLOUT_ROOT/libero10_pi0_${TAG}}"
OUT_DIR="${OUT_DIR:-$ROLLOUT_ROOT/eval_${TAG}}"
mkdir -p "$OUT_DIR"

read -r -a GPU_ARR <<< "$GPUS_STR"
N_GPUS="${#GPU_ARR[@]}"

if [[ ! -x "$EVAL_PY" ]]; then
  echo "ERROR: Eval Python not found: $EVAL_PY" >&2
  exit 1
fi
if [[ ! -d "$PI05_DIR" ]]; then
  echo "ERROR: Primary pi05 directory not found: $PI05_DIR" >&2
  exit 1
fi

# Ensure bundle exists for any available policy directory (rebuilds safely if interrupted mid-Pass-2)
ensure_bundle() {
  local rdir="$1"
  if [[ ! -f "$rdir/bundle/perception_index.json" || ! -f "$rdir/bundle/perception_features.npz" ]]; then
    echo "=== Building missing bundle for $rdir ==="
    CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "$LIBERO_PY" -u -m scripts.libero_long.collect_libero10_rollouts \
      --mode build-bundle \
      --run "$rdir" \
      --bundle-dir "$rdir/bundle" \
      --with-siglip \
      --overwrite
  fi
}

ensure_bundle "$PI05_DIR"
HAS_PI0=0
if [[ -d "$PI0_DIR" ]] && ls "$PI0_DIR"/shard*/manifest.jsonl >/dev/null 2>&1; then
  ensure_bundle "$PI0_DIR"
  HAS_PI0=1
fi

echo "================================================================"
echo "LIBERO-10 Full Zero-Shot VLM + SOTA + Cross-VLA Evaluation"
echo "  Repo:            $REPO_ROOT ($(git rev-parse --short HEAD))"
echo "  Eval Python:     $EVAL_PY"
echo "  GPUs:            ${GPU_ARR[*]} ($N_GPUS GPU(s))"
echo "  Primary (pi05):  $PI05_DIR/bundle"
echo "  Secondary (pi0): $( [[ "$HAS_PI0" -eq 1 ]] && echo "$PI0_DIR/bundle" || echo "NONE" )"
echo "  Output dir:      $OUT_DIR"
echo "  Decision stride: $DECISION_STRIDE (20 steps = 1.0s at replan=5)"
echo "================================================================"

# Helper: extract one VLM across all available GPUs in parallel (resumable), then merge
run_vlm_sharded() {
  local policy_tag="$1"
  local bundle_dir="$2"
  local vlm_tag="$3"
  local model_dir="$4"
  local batch_size="$5"
  local vout="$OUT_DIR/vlm_${policy_tag}_${vlm_tag}"

  if [[ -f "$vout/vlm_scores.npz" && -f "$vout/vlm_index.json" ]]; then
    echo "  [cached] ${policy_tag}/${vlm_tag} -> $vout"
    return 0
  fi
  if [[ ! -f "$model_dir/config.json" ]]; then
    echo "  [skip] model_dir missing config.json: $model_dir"
    return 1
  fi

  echo "  [launch] ${policy_tag}/${vlm_tag} across $N_GPUS GPU(s) (bs=$batch_size, stride=$DECISION_STRIDE) -> $vout"
  local pids=()
  local logs=()
  for ((si = 0; si < N_GPUS; si++)); do
    local gpu="${GPU_ARR[$si]}"
    local slog="$LOG_ROOT/libero10_vlm_${TAG}_${policy_tag}_${vlm_tag}_shard${si}.log"
    logs+=("$slog")
    CUDA_VISIBLE_DEVICES="$gpu" "$EVAL_PY" -u -m scripts.libero_long.extract_libero_vlm_scores \
      --bundle "$bundle_dir" \
      --output "$vout" \
      --model-dir "$model_dir" \
      --decision-stride "$DECISION_STRIDE" \
      --batch-size "$batch_size" \
      --shard-idx "$si" \
      --num-shards "$N_GPUS" \
      >"$slog" 2>&1 &
    pids+=("$!")
  done

  local failed=0
  for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
      echo "ERROR: VLM shard ${idx} failed! Tail of ${logs[$idx]}:" >&2
      tail -n 30 "${logs[$idx]}" >&2 || true
      failed=1
    fi
  done
  if [[ "$failed" -ne 0 ]]; then
    return 1
  fi

  if [[ "$N_GPUS" -gt 1 ]]; then
    "$EVAL_PY" -u -m scripts.libero_long.extract_libero_vlm_scores \
      --bundle "$bundle_dir" \
      --output "$vout" \
      --decision-stride "$DECISION_STRIDE" \
      --merge-only
  fi
}

PRIM_VLM_ARGS=()
SEC_VLM_ARGS=()

if [[ "$SKIP_VLM" -eq 0 ]]; then
  echo "=== Step 1: Zero-Shot VLM Extraction (BDDL Subgoals + Direct VLM Failure Judge) ==="
  VLM_SPECS=(
    "qwen3_vl_4b|$QWEN4B_DIR|20"
    "qwen3_vl_8b|$QWEN8B_DIR|14"
  )
  if [[ "$INCLUDE_2B" -eq 1 ]]; then
    VLM_SPECS+=("qwen3_vl_2b|$QWEN2B_DIR|24")
  fi

  for spec in "${VLM_SPECS[@]}"; do
    IFS='|' read -r vtag mdir bs <<< "$spec"
    if run_vlm_sharded "pi05" "$PI05_DIR/bundle" "$vtag" "$mdir" "$bs"; then
      PRIM_VLM_ARGS+=("${vtag}=$OUT_DIR/vlm_pi05_${vtag}")
    fi
    if [[ "$HAS_PI0" -eq 1 ]]; then
      if run_vlm_sharded "pi0" "$PI0_DIR/bundle" "$vtag" "$mdir" "$bs"; then
        SEC_VLM_ARGS+=("${vtag}=$OUT_DIR/vlm_pi0_${vtag}")
      fi
    fi
  done
fi

echo "=== Step 2/3: Running Full Cohort & Official-500 Benchmark Evaluations ==="
EVAL_CMD=(
  "$EVAL_PY" -u -m scripts.libero_long.eval_libero10_benchmark
  --primary-name pi05
  --primary-bundle "$PI05_DIR/bundle"
  --primary-run-roots "$PI05_DIR"
  --output "$OUT_DIR/results_full"
  --alphas 0.05 0.10
  --device cuda
)
if [[ "${#PRIM_VLM_ARGS[@]}" -gt 0 ]]; then
  EVAL_CMD+=(--primary-vlm "${PRIM_VLM_ARGS[@]}")
fi
if [[ "$HAS_PI0" -eq 1 ]]; then
  EVAL_CMD+=(
    --secondary-name pi0
    --secondary-bundle "$PI0_DIR/bundle"
    --secondary-run-roots "$PI0_DIR"
  )
  if [[ "${#SEC_VLM_ARGS[@]}" -gt 0 ]]; then
    EVAL_CMD+=(--secondary-vlm "${SEC_VLM_ARGS[@]}")
  fi
fi

if [[ "$SKIP_PASS1_SLICE" -eq 0 && "$N_GPUS" -ge 2 ]]; then
  EVAL_P1_CMD=(
    "$EVAL_PY" -u -m scripts.libero_long.eval_libero10_benchmark
    --primary-name pi05
    --primary-bundle "$PI05_DIR/bundle"
    --primary-run-roots "$PI05_DIR"
    --output "$OUT_DIR/results_official500"
    --alphas 0.05 0.10
    --max-seed 50
    --device cuda
  )
  if [[ "${#PRIM_VLM_ARGS[@]}" -gt 0 ]]; then
    EVAL_P1_CMD+=(--primary-vlm "${PRIM_VLM_ARGS[@]}")
  fi
  if [[ "$HAS_PI0" -eq 1 ]]; then
    EVAL_P1_CMD+=(
      --secondary-name pi0
      --secondary-bundle "$PI0_DIR/bundle"
      --secondary-run-roots "$PI0_DIR"
    )
    if [[ "${#SEC_VLM_ARGS[@]}" -gt 0 ]]; then
      EVAL_P1_CMD+=(--secondary-vlm "${SEC_VLM_ARGS[@]}")
    fi
  fi

  LOG_FULL="$LOG_ROOT/libero10_eval_${TAG}_full.log"
  LOG_P500="$LOG_ROOT/libero10_eval_${TAG}_official500.log"
  echo "  Launching results_full on GPU ${GPU_ARR[0]} -> $LOG_FULL"
  echo "  Launching results_official500 on GPU ${GPU_ARR[1]} -> $LOG_P500"
  CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "${EVAL_CMD[@]}" >"$LOG_FULL" 2>&1 &
  PID_FULL=$!
  CUDA_VISIBLE_DEVICES="${GPU_ARR[1]}" "${EVAL_P1_CMD[@]}" >"$LOG_P500" 2>&1 &
  PID_P500=$!
  wait "$PID_FULL"
  wait "$PID_P500"
  tail -n 35 "$LOG_FULL"
  tail -n 35 "$LOG_P500"
else
  CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "${EVAL_CMD[@]}" \
    2>&1 | tee "$LOG_ROOT/libero10_eval_${TAG}_full.log"
  if [[ "$SKIP_PASS1_SLICE" -eq 0 ]]; then
    echo "=== Step 3: Running Exact Canonical Official 500-Rollout Slice (seed < 50) ==="
    CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "${EVAL_CMD[@]}" \
      --output "$OUT_DIR/results_official500" \
      --max-seed 50 \
      2>&1 | tee "$LOG_ROOT/libero10_eval_${TAG}_official500.log"
  fi
fi

echo "================================================================"
echo "ALL LIBERO-10 EVALUATIONS COMPLETE at $(date)"
echo "  Full cohort:     $OUT_DIR/results_full/libero10_benchmark_summary.json"
echo "  Official 500:    $OUT_DIR/results_official500/libero10_benchmark_summary.json"
echo "================================================================"
