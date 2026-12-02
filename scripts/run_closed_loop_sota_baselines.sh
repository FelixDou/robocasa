#!/usr/bin/env bash
# Fast (~2 min) Closed-Loop Renewal & Finite-Budget DP evaluation for Stage-1 SOTA baselines
# (Hide-and-Seek + Zero, ActProbe, FIPER-RND, PCA-KMeans, Direct VLM Judge) on XR-1 (360) & RLDX-1 (120).
# Reuses cached features and cached Direct VLM Judge NPZs on /gs/bs (zero VLM inference).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
SAFE_ROOT="$STORAGE/robocasa_rollouts/safe"
LOGDIR="$STORAGE/robocasa_logs/eval"
mkdir -p "$LOGDIR"

PY="${EVAL_PY:-$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python}"
XR1_EVAL="${XR1_EVAL_ROOT:-$SAFE_ROOT/xr1_benchmark18_eval_20261129_093142}"
XR1_PILOT6="${PILOT6_RUN_DIR:-$SAFE_ROOT/xr1_recovery_pilot6_full_20261128_142543}"
XR1_BENCH12="${BENCH12_RUN_DIR:-$(ls -1dt "$SAFE_ROOT"/xr1_recovery_bench12new_full_* 2>/dev/null | head -n 1)}"
RLDX_RUN="${RLDX_RUN_ROOT:-$SAFE_ROOT/rldx1_recovery_transfer6_full_20261129_190747}"
RLDX_EVAL="${RLDX_EVAL_ROOT:-$SAFE_ROOT/rldx1_cross_vla_eval_20261129_235525}"
P0_DIR="${P0_DIR:-$(ls -1dt "$SAFE_ROOT"/p0_p2a_experiments_* 2>/dev/null | head -n 1)}"

OUT_JSON="${OUT_JSON:-$P0_DIR/closed_loop_sota_baselines.json}"
LOG_FILE="$LOGDIR/closed_loop_sota_baselines_$(date +%Y%m%d_%H%M%S).log"

export CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0 NO_ALBUMENTATIONS_UPDATE=1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

"$PY" -u -m scripts.xr1_lead_time.eval_closed_loop_sota_baselines \
  --xr1-bundle "$XR1_EVAL/features" \
  --xr1-runs "$XR1_PILOT6" "$XR1_BENCH12" \
  --xr1-judge-dir "$P0_DIR/p0a_direct_judge_xr1" \
  --rldx-bundle "$RLDX_EVAL/features" \
  --rldx-runs "$RLDX_RUN" \
  --rldx-judge-dir "$P0_DIR/p0a_direct_judge_rldx1" \
  --output "$OUT_JSON" \
  --epochs 80 2>&1 | tee "$LOG_FILE"

ls -lh "$OUT_JSON"
