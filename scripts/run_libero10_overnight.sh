#!/usr/bin/env bash
# Overnight LIBERO-10 two-policy (pi05 + pi0) staged collection launcher.
#
# Runs in 4 resumable stages so both canonical 500-rollout (50/task) bundles finish
# FIRST (~2.3 hr), then extends both policies to 100/task (1,000 rollouts each =
# 2,000 total LIBERO-10 rollouts, ~4.6 hr total on 2 GPUs):
#   Stage 1: pi05 50/task  (official init states 0..49) -> bundle
#   Stage 2: pi0  50/task  (official init states 0..49) -> bundle
#   Stage 3: pi05 100/task (+repeat pass 50..99, resumed in place) -> bundle
#   Stage 4: pi0  100/task (+repeat pass 50..99, resumed in place) -> bundle
#
# Usage:
#   bash scripts/run_libero10_overnight.sh --tag 20261204_overnight --gpus "0 1"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STORAGE_BS="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
ROLLOUT_ROOT="${ROBOCASA_ROLLOUT_ROOT:-$STORAGE_BS/robocasa_rollouts}/libero10"

TAG="$(date +%Y%m%d_%H%M%S)"
GPUS_STR="0 1"
PASS1_N=50
PASS2_N=100
REPLAN_STEPS=5

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --gpus) GPUS_STR="$2"; shift 2 ;;
    --pass1) PASS1_N="$2"; shift 2 ;;
    --pass2) PASS2_N="$2"; shift 2 ;;
    --replan-steps) REPLAN_STEPS="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

PI05_DIR="$ROLLOUT_ROOT/libero10_pi05_${TAG}"
PI0_DIR="$ROLLOUT_ROOT/libero10_pi0_${TAG}"

echo "================================================================"
echo "LIBERO-10 Overnight Two-Policy Collection (TAG=$TAG)"
echo "  GPUs:     $GPUS_STR"
echo "  Pass 1:   ${PASS1_N}/task per policy (official 500 each)"
echo "  Pass 2:   ${PASS2_N}/task per policy (1,000 each = 2,000 total)"
echo "  pi05 dir: $PI05_DIR"
echo "  pi0 dir:  $PI0_DIR"
echo "================================================================"

echo "[Stage 1/4] $(date) — pi05 Pass 1 (${PASS1_N}/task)"
bash scripts/run_libero10_collect.sh \
  --model-family pi05 \
  --num-rollouts "$PASS1_N" \
  --replan-steps "$REPLAN_STEPS" \
  --gpus "$GPUS_STR" \
  --out-dir "$PI05_DIR"

echo "[Stage 2/4] $(date) — pi0 Pass 1 (${PASS1_N}/task)"
bash scripts/run_libero10_collect.sh \
  --model-family pi0 \
  --num-rollouts "$PASS1_N" \
  --replan-steps "$REPLAN_STEPS" \
  --gpus "$GPUS_STR" \
  --out-dir "$PI0_DIR"

if [[ "$PASS2_N" -gt "$PASS1_N" ]]; then
  echo "[Stage 3/4] $(date) — pi05 Pass 2 (${PASS2_N}/task, resuming in place)"
  bash scripts/run_libero10_collect.sh \
    --model-family pi05 \
    --num-rollouts "$PASS2_N" \
    --replan-steps "$REPLAN_STEPS" \
    --gpus "$GPUS_STR" \
    --out-dir "$PI05_DIR"

  echo "[Stage 4/4] $(date) — pi0 Pass 2 (${PASS2_N}/task, resuming in place)"
  bash scripts/run_libero10_collect.sh \
    --model-family pi0 \
    --num-rollouts "$PASS2_N" \
    --replan-steps "$REPLAN_STEPS" \
    --gpus "$GPUS_STR" \
    --out-dir "$PI0_DIR"
fi

echo "================================================================"
echo "ALL STAGES COMPLETE at $(date)"
echo "  pi05 bundle: $PI05_DIR/bundle"
echo "  pi0 bundle:  $PI0_DIR/bundle"
echo "================================================================"
