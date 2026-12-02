#!/usr/bin/env bash
# Stage 4 (P2b): Multi-Scale & Multi-Family VLM Perception-to-Monitoring Scaling Law.
#
# Tests BOTH same-family scaling (Qwen3-VL-2B -> 4B -> 4B-LoRA -> 8B) AND distinct
# VLM families/architectures (Qwen2.5-VL-7B, SmolVLM2-2.2B [SigLIP+SmolLM2],
# InternVL3-8B-hf [InternViT]) on the EXACT 360 XR-1 rollouts (18 tasks).
#
# Usage:
#   # Step 1 (login node or compute node with HF access): download weights to /gs/bs
#   bash scripts/run_p2b_vlm_scaling.sh --download-only
#
#   # Step 2 (GPU node; auto-shards across 1 or 2+ GPUs, fully resumable via OUT_DIR):
#   nohup bash scripts/run_p2b_vlm_scaling.sh \
#     >/gs/bs/tga-shinoda/felid/robocasa_logs/eval/p2b_vlm_scaling_nohup.log 2>&1 &
#
# Optional overrides:
#   VLM_SPECS  Space-separated "tag=hf_repo_id" entries (defaults to 4 cross-scale/cross-family VLMs)
#   EVAL_GPUS  Space-separated GPU indices (default: auto-detected via nvidia-smi)
#   OUT_DIR    Existing output dir under /gs/bs/.../safe/ to resume
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

MODE="run"
if [[ $# -eq 1 && "$1" == "--download-only" ]]; then
  MODE="download"
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash $0 [--download-only]" >&2
  exit 2
fi

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
SAFE_ROOT="$STORAGE/robocasa_rollouts/safe"
LOGDIR="$STORAGE/robocasa_logs/eval"
CKPT_ROOT="$STORAGE/robocasa_checkpoints/vlm_scaling"
mkdir -p "$LOGDIR" "$CKPT_ROOT"

PY="${EVAL_PY:-$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python}"
QWEN4B_DIR="${QWEN3_VL_DIR:-$STORAGE/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"
XR1_EVAL="${XR1_EVAL_ROOT:-$SAFE_ROOT/xr1_benchmark18_eval_20261129_093142}"
XR1_PILOT6="${PILOT6_RUN_DIR:-$SAFE_ROOT/xr1_recovery_pilot6_full_20261128_142543}"
XR1_BENCH12="${BENCH12_RUN_DIR:-$(ls -1dt "$SAFE_ROOT"/xr1_recovery_bench12new_full_* 2>/dev/null | head -n 1)}"

export HF_HOME="$STORAGE/hf_home"
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0 NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# Un-gated Apache-2.0/MIT multi-scale & multi-family VLM suite (all stored strictly on /gs/bs!)
if [[ -n "${VLM_SPECS:-}" ]]; then
  read -r -a MODEL_PAIRS <<< "$VLM_SPECS"
else
  MODEL_PAIRS=(
    "qwen3_vl_2b=Qwen/Qwen3-VL-2B-Instruct"
    "qwen3_vl_8b=Qwen/Qwen3-VL-8B-Instruct"
    "smolvlm2_2b=HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    "internvl3_8b=OpenGVLab/InternVL3-8B-hf"
    "qwen25_vl_7b=Qwen/Qwen2.5-VL-7B-Instruct"
  )
fi

if [[ "$MODE" == "download" ]]; then
  echo "=== Stage 4 (P2b): Downloading VLM checkpoints to $CKPT_ROOT (strictly /gs/bs) ==="
  for pair in "${MODEL_PAIRS[@]}"; do
    tag="${pair%%=*}"
    repo_id="${pair#*=}"
    dest="$CKPT_ROOT/$tag"
    if [[ -f "$dest/config.json" ]]; then
      echo "  [cached] $tag ($repo_id) -> $dest"
      continue
    fi
    echo "  [download] $tag ($repo_id) -> $dest"
    "$PY" - "$repo_id" "$dest" <<'PY' || echo "  [WARN] Failed to download $repo_id; skipping"
import sys
from huggingface_hub import snapshot_download
repo_id, dest = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=repo_id,
    local_dir=dest,
    ignore_patterns=["*.gguf", "*.bin.index.json", "original/*", "*.onnx"],
)
print(f"  [ok] downloaded {repo_id} -> {dest}", flush=True)
PY
  done
  echo "=== Download complete ==="
  ls -d "$CKPT_ROOT"/* 2>/dev/null || true
  exit 0
fi

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$SAFE_ROOT/p2b_vlm_scaling_${TS}}"
mkdir -p "$OUT_DIR"
MASTER_LOG="$LOGDIR/${OUT_DIR##*/}_master.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

GPUS=()
if [[ -n "${EVAL_GPUS:-}" ]]; then
  read -r -a GPUS <<< "$EVAL_GPUS"
else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi

echo "========================================================================"
echo "=== STAGE 4 (P2b): MULTI-SCALE & MULTI-FAMILY VLM SCALING BENCHMARK ==="
echo "Repo:       $REPO ($(git rev-parse --short HEAD))"
echo "GPUs:       ${GPUS[*]}"
echo "Ckpt root:  $CKPT_ROOT"
echo "Out dir:    $OUT_DIR"
echo "========================================================================"

# 1. Measure single-query latency for already-scored Qwen3-VL-4B-Instruct (5 seconds!)
if [[ ! -f "$OUT_DIR/qwen3_vl_4b_zs/latency_benchmark.json" ]]; then
  echo "=== [Latency] Benchmarking cached Qwen3-VL-4B-Instruct ==="
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -u -m scripts.xr1_lead_time.eval_vlm_scaling_p2b \
    --mode latency-only \
    --tag qwen3_vl_4b_zs \
    --model-dir "$QWEN4B_DIR" \
    --output-dir "$OUT_DIR"
fi

# 2. Discover downloaded candidate VLMs & benchmark uncontended single-query latency sequentially
READY_TAGS=()
for pair in "${MODEL_PAIRS[@]}"; do
  tag="${pair%%=*}"
  dest="$CKPT_ROOT/$tag"
  if [[ -f "$dest/config.json" ]]; then
    READY_TAGS+=("$tag")
    if [[ "${FORCE_LATENCY:-0}" == "1" || ! -f "$OUT_DIR/$tag/latency_benchmark.json" ]]; then
      echo "=== [Latency] Benchmarking $tag sequentially on GPU ${GPUS[0]} ==="
      CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -u -m scripts.xr1_lead_time.eval_vlm_scaling_p2b \
        --mode latency-only \
        --tag "$tag" \
        --model-dir "$dest" \
        --output-dir "$OUT_DIR" || echo "  [WARN] Latency preflight failed for $tag; skipping"
    fi
  else
    echo "  [skip] $tag not downloaded at $dest (run with --download-only first)"
  fi
done

NUM_SHARDS="${#GPUS[@]}"
if (( NUM_SHARDS > ${#READY_TAGS[@]} )); then
  NUM_SHARDS="${#READY_TAGS[@]}"
fi

PIDS=()
for ((s = 0; s < NUM_SHARDS; s++)); do
  gpu="${GPUS[$s]}"
  shard_tags=()
  for ((i = s; i < ${#READY_TAGS[@]}; i += NUM_SHARDS)); do
    shard_tags+=("${READY_TAGS[$i]}")
  done
  echo "Shard $s (GPU $gpu): ${shard_tags[*]}"
  (
    for tag in "${shard_tags[@]}"; do
      dest="$CKPT_ROOT/$tag"
      if [[ -f "$OUT_DIR/$tag/vlm_destination_scores.npz" && -f "$OUT_DIR/$tag/latency_benchmark.json" ]]; then
        echo "  [Shard $s] Skipping $tag (already extracted)"
        continue
      fi
      bs=16
      if [[ "$tag" == *8b* || "$tag" == *7b* ]]; then
        bs=12
      fi
      echo "  [Shard $s / GPU $gpu] Extracting $tag from $dest (batch_size=$bs)..."
      if ! CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u -m scripts.xr1_lead_time.eval_vlm_scaling_p2b \
        --mode extract \
        --tag "$tag" \
        --model-dir "$dest" \
        --run "$XR1_PILOT6" "$XR1_BENCH12" \
        --decision-stride 2 \
        --batch-size "$bs" \
        --output-dir "$OUT_DIR"; then
        echo "  [WARN][Shard $s] Model $tag failed; continuing with remaining VLMs" >&2
      fi
    done
  ) >"$LOGDIR/${OUT_DIR##*/}_shard${s}.log" 2>&1 &
  PIDS+=("$!")
done

for pid in "${PIDS[@]}"; do
  wait "$pid" || true
done

# 3. Unified Evaluation across No-VLM + all available VLMs + 4B-LoRA + Simulator Oracle
EVAL_SPECS=(
  "qwen3_vl_4b_zs=$XR1_EVAL/vlm_zeroshot_all18"
)
if [[ -f "$XR1_EVAL/vlm_lora_10to8/vlm_destination_scores.npz" ]]; then
  EVAL_SPECS+=("qwen3_vl_4b_lora10_ho8=$XR1_EVAL/vlm_lora_10to8")
fi
for tag in "${READY_TAGS[@]}"; do
  if [[ -f "$OUT_DIR/$tag/vlm_destination_scores.npz" ]]; then
    EVAL_SPECS+=("${tag}=${OUT_DIR}/${tag}")
  fi
done

echo ""
echo "=== Evaluating unified P2b VLM scaling suite (${#EVAL_SPECS[@]} VLM bundles + No-VLM + Oracle) ==="
CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -u -m scripts.xr1_lead_time.eval_vlm_scaling_p2b \
  --mode eval \
  --features "$XR1_EVAL/features" \
  --vlm-spec "${EVAL_SPECS[@]}" \
  --alphas 0.05 0.10 \
  --reset-steps 60 \
  --output-dir "$OUT_DIR"

tar -C "$OUT_DIR" -czf "$OUT_DIR/p2b_vlm_scaling_summary.tar.gz" \
  p2b_vlm_scaling_summary.json \
  $(cd "$OUT_DIR" && ls */latency_benchmark.json 2>/dev/null || true)
ls -lh "$OUT_DIR/p2b_vlm_scaling_summary.tar.gz"
echo "=== STAGE 4 (P2b) COMPLETE: $OUT_DIR ==="
