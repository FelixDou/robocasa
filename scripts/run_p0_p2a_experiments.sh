#!/usr/bin/env bash
# Stage 1 Offline Paper Strengthening Suite (P0a + P0b + P2a):
#   1. P2a (~20s): Cross-policy few-shot calibration curve & black-box non-grasp routing (XR-1 -> RLDX-1)
#   2. P0b (~8m): Exact published SOTA baselines (Hide-and-Seek + controls, ActProbe, FIPER-RND,
#                 PCA-KMeans) on the EXACT 360 XR-1 and 120 RLDX-1 cohorts
#   3. P0a (~25m): Direct VLM-as-Failure-Judge (Qwen3-VL-4B-Instruct, 3 prompts + ensemble)
#                 on the EXACT 360 XR-1 and 120 RLDX-1 videos at identical 1.6s physical cadence
#
# All outputs go to /gs/bs/tga-shinoda/felid/robocasa_rollouts/safe/p0_p2a_experiments_<ts>
# and logs to /gs/bs/tga-shinoda/felid/robocasa_logs/eval.
# Resumable via OUT_DIR=<existing_dir> bash scripts/run_p0_p2a_experiments.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
SAFE_ROOT="$STORAGE/robocasa_rollouts/safe"
LOGDIR="$STORAGE/robocasa_logs/eval"
mkdir -p "$LOGDIR"

PY="${EVAL_PY:-$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python}"
QWEN_DIR="${QWEN3_VL_DIR:-$STORAGE/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"

XR1_EVAL="${XR1_EVAL_ROOT:-$SAFE_ROOT/xr1_benchmark18_eval_20261129_093142}"
XR1_PILOT6="${PILOT6_RUN_DIR:-$SAFE_ROOT/xr1_recovery_pilot6_full_20261128_142543}"
XR1_BENCH12="${BENCH12_RUN_DIR:-$(ls -1dt "$SAFE_ROOT"/xr1_recovery_bench12new_full_* 2>/dev/null | head -n 1)}"
RLDX_RUN="${RLDX_RUN_ROOT:-$SAFE_ROOT/rldx1_recovery_transfer6_full_20261129_190747}"
RLDX_EVAL="${RLDX_EVAL_ROOT:-$SAFE_ROOT/rldx1_cross_vla_eval_20261129_235525}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$SAFE_ROOT/p0_p2a_experiments_${TS}}"
mkdir -p "$OUT_DIR"

export CUDA_VISIBLE_DEVICES="${EVAL_GPU:-0}"
export HF_HOME="$STORAGE/hf_home"
export TRANSFORMERS_CACHE="$STORAGE/hf_home/transformers"
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0 NO_ALBUMENTATIONS_UPDATE=1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

MASTER_LOG="$LOGDIR/${OUT_DIR##*/}_master.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "========================================================================"
echo "=== STAGE 1 OFFLINE SUITE: P2a + P0b (SOTA) + P0a (Direct VLM Judge) ==="
echo "Repo:       $REPO ($(git rev-parse --short HEAD))"
echo "GPU:        $CUDA_VISIBLE_DEVICES"
echo "Python:     $PY"
echo "XR1 eval:   $XR1_EVAL"
echo "XR1 runs:   $XR1_PILOT6  +  $XR1_BENCH12"
echo "RLDX run:   $RLDX_RUN"
echo "RLDX eval:  $RLDX_EVAL"
echo "Out dir:    $OUT_DIR"
echo "========================================================================"

echo ""
echo "=== [1/5] P2a: Cross-Policy Few-Shot Calibration & Non-Grasp Routing (XR-1 -> RLDX-1) ==="
if [[ ! -f "$OUT_DIR/p2a/p2a_cross_policy_calibration.json" ]]; then
  "$PY" -u -m scripts.xr1_lead_time.eval_cross_policy_calibration_p2a \
    --xr1-features "$XR1_EVAL/features" \
    --xr1-vlm-zs "$XR1_EVAL/vlm_zeroshot_all18" \
    --rldx-features "$RLDX_EVAL/features" \
    --rldx-vlm-llm "$RLDX_EVAL/vlm_llm_graph_lora10" \
    --output "$OUT_DIR/p2a" \
    --alphas 0.05 0.10 \
    --num-draws 40
else
  echo "Skipping P2a (already exists)"
fi

echo ""
echo "=== [2/5] P0b: Exact Published Baselines (Hide-and-Seek, ActProbe, FIPER-RND, PCA-KMeans) on XR-1 (360) ==="
if [[ ! -f "$OUT_DIR/p0b_sota/sota_vla_baselines_xr1.json" ]]; then
  "$PY" -u -m scripts.xr1_lead_time.eval_sota_vla_baselines_exact360 \
    --bundle "$XR1_EVAL/features" \
    --run "$XR1_PILOT6" "$XR1_BENCH12" \
    --output "$OUT_DIR/p0b_sota" \
    --cohort xr1 \
    --alphas 0.05 0.10 \
    --epochs 80
else
  echo "Skipping P0b XR-1 (already exists)"
fi

echo ""
echo "=== [3/5] P0b: Exact Published Baselines on RLDX-1 (120, with overlapping ActProbe 16>8) ==="
if [[ ! -f "$OUT_DIR/p0b_sota/sota_vla_baselines_rldx1.json" ]]; then
  "$PY" -u -m scripts.xr1_lead_time.eval_sota_vla_baselines_exact360 \
    --bundle "$RLDX_EVAL/features" \
    --run "$RLDX_RUN" \
    --output "$OUT_DIR/p0b_sota" \
    --cohort rldx1 \
    --alphas 0.05 0.10 \
    --epochs 80
else
  echo "Skipping P0b RLDX-1 (already exists)"
fi

echo ""
echo "=== [4/5] P0a: Direct VLM-as-Failure-Judge (Qwen3-VL-4B, 3 prompts) on XR-1 (360 rollouts, stride=2) ==="
if [[ ! -f "$OUT_DIR/p0a_direct_judge_xr1/vlm_direct_judge_eval_xr1.json" ]]; then
  "$PY" -u -m scripts.xr1_lead_time.eval_vlm_direct_judge \
    --mode all \
    --run "$XR1_PILOT6" "$XR1_BENCH12" \
    --features "$XR1_EVAL/features" \
    --judge-dir "$OUT_DIR/p0a_direct_judge_xr1" \
    --output "$OUT_DIR/p0a_direct_judge_xr1" \
    --model-dir "$QWEN_DIR" \
    --decision-stride 2 \
    --batch-size 16 \
    --cohort xr1 \
    --alphas 0.05 0.10
else
  echo "Skipping P0a XR-1 (already exists)"
fi

echo ""
echo "=== [5/5] P0a: Direct VLM-as-Failure-Judge (Qwen3-VL-4B, 3 prompts) on RLDX-1 (120 rollouts, stride=4) ==="
if [[ ! -f "$OUT_DIR/p0a_direct_judge_rldx1/vlm_direct_judge_eval_rldx1.json" ]]; then
  "$PY" -u -m scripts.xr1_lead_time.eval_vlm_direct_judge \
    --mode all \
    --run "$RLDX_RUN" \
    --features "$RLDX_EVAL/features" \
    --judge-dir "$OUT_DIR/p0a_direct_judge_rldx1" \
    --output "$OUT_DIR/p0a_direct_judge_rldx1" \
    --model-dir "$QWEN_DIR" \
    --decision-stride 4 \
    --batch-size 16 \
    --cohort rldx1 \
    --alphas 0.05 0.10
else
  echo "Skipping P0a RLDX-1 (already exists)"
fi

echo ""
echo "=== Packaging Lightweight P0+P2a Summary Tarball ==="
tar -C "$OUT_DIR" -czf "$OUT_DIR/p0_p2a_summaries.tar.gz" \
  p2a/p2a_cross_policy_calibration.json \
  p0b_sota/sota_vla_baselines_xr1.json \
  p0b_sota/sota_vla_baselines_rldx1.json \
  p0a_direct_judge_xr1/vlm_direct_judge_eval_xr1.json \
  p0a_direct_judge_rldx1/vlm_direct_judge_eval_rldx1.json
ls -lh "$OUT_DIR/p0_p2a_summaries.tar.gz"
echo "=== STAGE 1 COMPLETE: $OUT_DIR ==="
