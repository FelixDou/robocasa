#!/usr/bin/env bash
# Step 2 Evaluation Pipeline: Cross-VLA Zero-Shot Black-Box Transfer (XR-1 -> RLDX-1).
#
# Runs all four offline evaluation stages on a freshly collected RLDX-1 rollout root:
#   1. Extract strictly causal SigLIP-3cam + RLDX MSAT + state_history + executed_actions_w16
#   2. Generate 100% automated LLM task graphs & score RLDX-1 with base ZS Qwen3-VL-4B
#      (decision_stride=4 at replan=8 => exact 32-step = 1.6 s physical cadence matching XR-1!)
#   3. Score RLDX-1 with XR-1 10-Train LoRA Qwen3-VL-4B on the exact same LLM task graphs
#   4. Run eval_cross_vla_rldx1.py (zero-shot grasp transfer, Protocol R-A 5-fold,
#      Protocol R-B true zero-shot & strict double zero-shot, exact STAC-Single 16>8,
#      in-domain RLDX baselines, and XR-1->RLDX zero-shot transferred baselines)
#
# Usage:
#   bash scripts/run_rldx1_cross_vla_eval.sh <RLDX_RUN_ROOT> [EVAL_OUT_DIR]
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash $0 <RLDX_RUN_ROOT> [EVAL_OUT_DIR]" >&2
  exit 2
fi

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

RLDX_RUN="$1"
STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
XR1_EVAL="${XR1_EVAL_ROOT:-$STORAGE/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142}"
PY="${EVAL_PY:-$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python}"
QWEN_DIR="${QWEN3_VL_DIR:-$STORAGE/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"
VLM_STRIDE="${VLM_DECISION_STRIDE:-4}"
VLM_BATCH="${VLM_BATCH_SIZE:-16}"

if [[ $# -eq 2 ]]; then
  EVAL_OUT="$2"
else
  TAG="rldx1_cross_vla_eval_$(date +%Y%m%d_%H%M%S)"
  EVAL_OUT="$STORAGE/robocasa_rollouts/safe/$TAG"
fi
LOGDIR="$STORAGE/robocasa_logs/eval"
mkdir -p "$EVAL_OUT" "$LOGDIR"

MASTER_LOG="$LOGDIR/${EVAL_OUT##*/}_master.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

export HF_HOME="$STORAGE/hf_home"
export TRANSFORMERS_CACHE="$STORAGE/hf_home/transformers"
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0 NO_ALBUMENTATIONS_UPDATE=1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "=== Step 2: Cross-VLA RLDX-1 Evaluation Pipeline ==="
echo "RLDX run:  $RLDX_RUN"
echo "XR-1 eval: $XR1_EVAL"
echo "Eval out:  $EVAL_OUT"
echo "Python:    $PY"
echo "Code:      $(git rev-parse --short HEAD)"

if [[ ! -f "$EVAL_OUT/features/perception_index.json" ]]; then
  echo "=== [1/4] Extract RLDX-1 perception features ==="
  "$PY" -u -m scripts.xr1_lead_time.extract_perception_features \
    --run "$RLDX_RUN" \
    --output "$EVAL_OUT/features"
fi

if [[ ! -f "$EVAL_OUT/vlm_llm_graph_zs/vlm_destination_index.json" ]]; then
  echo "=== [2/4] Generate LLM task graphs & score RLDX-1 with base ZS Qwen3-VL-4B (stride=$VLM_STRIDE) ==="
  "$PY" -u -m scripts.xr1_lead_time.generate_llm_task_graphs \
    --run "$RLDX_RUN" \
    --output "$EVAL_OUT/vlm_llm_graph_zs" \
    --model-dir "$QWEN_DIR" \
    --decision-stride "$VLM_STRIDE" \
    --batch-size "$VLM_BATCH"
fi

LORA_PT="$XR1_EVAL/vlm_lora_10to8/lora_adapter_train10.pt"
LORA_ARGS=()
if [[ -f "$LORA_PT" ]]; then
  if [[ ! -f "$EVAL_OUT/vlm_llm_graph_lora10/vlm_destination_index.json" ]]; then
    echo "=== [3/4] Score RLDX-1 with XR-1 Train-10 LoRA Qwen3-VL-4B (reusing LLM task graphs) ==="
    "$PY" -u -m scripts.xr1_lead_time.generate_llm_task_graphs \
      --run "$RLDX_RUN" \
      --output "$EVAL_OUT/vlm_llm_graph_lora10" \
      --model-dir "$QWEN_DIR" \
      --existing-graphs "$EVAL_OUT/vlm_llm_graph_zs/llm_task_graphs.json" \
      --lora-checkpoint "$LORA_PT" \
      --decision-stride "$VLM_STRIDE" \
      --batch-size "$VLM_BATCH"
  fi
  LORA_ARGS=(--rldx-vlm-llm-lora "$EVAL_OUT/vlm_llm_graph_lora10")
fi

echo "=== [4/4] Run Cross-VLA Transfer & RLDX-1 Standard VLA Baselines ==="
RES_DIR="$EVAL_OUT/cross_vla_results"
rm -rf "$RES_DIR"
"$PY" -u -m scripts.xr1_lead_time.eval_cross_vla_rldx1 \
  --xr1-features "$XR1_EVAL/features" \
  --xr1-vlm-zs "$XR1_EVAL/vlm_zeroshot_all18" \
  --rldx-features "$EVAL_OUT/features" \
  --rldx-vlm-llm-zs "$EVAL_OUT/vlm_llm_graph_zs" \
  "${LORA_ARGS[@]}" \
  --rldx-raw-runs "$RLDX_RUN" \
  --output "$RES_DIR"

tar -C "$EVAL_OUT" -czf "$EVAL_OUT/rldx1_cross_vla_summaries.tar.gz" \
  cross_vla_results/cross_vla_rldx1_results.json \
  vlm_llm_graph_zs/llm_task_graphs.json
ls -lh "$EVAL_OUT/rldx1_cross_vla_summaries.tar.gz"
echo "Done: $EVAL_OUT"
