#!/usr/bin/env bash
# LIBERO-10 Clean 2-Image VLM Prompt v2 Extraction & Full Re-Evaluation
#
# Re-scores ONLY the BDDL subgoal questions on the existing 2,000 LIBERO-10 rollouts
# (1,000 pi05 + 1,000 pi0) using clean 2-image prompt v2 (removing the contradictory
# "side-by-side" wording and adding explicit gripper-release disambiguation), while
# reusing the exact unchanged Direct VLM Judge scores from the v1 eval bundle (~2.5x faster).
#
# Usage:
#   # Both Qwen3-VL-8B and Qwen3-VL-4B on 2 GPUs (~20-25 min total):
#   nohup bash scripts/run_libero10_vlm_v2.sh \
#     --tag 20261204_overnight --gpus "0 1" \
#     >/gs/bs/tga-shinoda/felid/robocasa_logs/eval/libero10_vlmv2_20261204_master.log 2>&1 &
#
#   # Fast 8B-only pass (~14 min total):
#   nohup bash scripts/run_libero10_vlm_v2.sh \
#     --tag 20261204_overnight --gpus "0 1" --8b-only \
#     >/gs/bs/tga-shinoda/felid/robocasa_logs/eval/libero10_vlmv2_8b_master.log 2>&1 &
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STORAGE_BS="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
ROLLOUT_ROOT="${ROBOCASA_ROLLOUT_ROOT:-$STORAGE_BS/robocasa_rollouts}/libero10"
LOG_ROOT="${ROBOCASA_LOG_ROOT:-$STORAGE_BS/robocasa_logs}/eval"
mkdir -p "$LOG_ROOT"

EVAL_PY="${EVAL_PY:-$STORAGE_BS/envs/xiaomi_robotics_1_robocasa365/bin/python}"
QWEN4B_DIR="${QWEN3_VL_4B_DIR:-$STORAGE_BS/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"
QWEN8B_DIR="${QWEN3_VL_8B_DIR:-$STORAGE_BS/robocasa_checkpoints/vlm_scaling/qwen3_vl_8b}"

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
V1_EVAL_DIR=""
OUT_DIR=""
GPUS_STR="0 1"
DECISION_STRIDE=4
ONLY_8B=0
SKIP_PASS1_SLICE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --pi05-dir) PI05_DIR="$2"; shift 2 ;;
    --pi0-dir) PI0_DIR="$2"; shift 2 ;;
    --v1-eval-dir) V1_EVAL_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --gpus) GPUS_STR="$2"; shift 2 ;;
    --decision-stride) DECISION_STRIDE="$2"; shift 2 ;;
    --8b-only) ONLY_8B=1; shift ;;
    --skip-pass1-slice) SKIP_PASS1_SLICE=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

PI05_DIR="${PI05_DIR:-$ROLLOUT_ROOT/libero10_pi05_${TAG}}"
PI0_DIR="${PI0_DIR:-$ROLLOUT_ROOT/libero10_pi0_${TAG}}"
V1_EVAL_DIR="${V1_EVAL_DIR:-$ROLLOUT_ROOT/eval_${TAG}}"
OUT_DIR="${OUT_DIR:-$ROLLOUT_ROOT/eval_${TAG}_vlmv2}"
mkdir -p "$OUT_DIR"

read -r -a GPU_ARR <<< "$GPUS_STR"
N_GPUS="${#GPU_ARR[@]}"

if [[ ! -x "$EVAL_PY" ]]; then
  echo "ERROR: Eval Python not found: $EVAL_PY" >&2
  exit 1
fi
if [[ ! -f "$PI05_DIR/bundle/perception_index.json" || ! -f "$PI0_DIR/bundle/perception_index.json" ]]; then
  echo "ERROR: Expected merged bundles under $PI05_DIR/bundle and $PI0_DIR/bundle" >&2
  exit 1
fi

echo "================================================================"
echo "LIBERO-10 Clean 2-Image VLM Prompt v2 Extraction & Re-Evaluation"
echo "  Repo:            $REPO_ROOT ($(git rev-parse --short HEAD))"
echo "  GPUs:            ${GPU_ARR[*]} ($N_GPUS GPU(s))"
echo "  pi05 bundle:     $PI05_DIR/bundle"
echo "  pi0 bundle:      $PI0_DIR/bundle"
echo "  v1 reference:    $V1_EVAL_DIR"
echo "  Output dir:      $OUT_DIR"
echo "  Decision stride: $DECISION_STRIDE"
echo "  Models:          $( [[ "$ONLY_8B" -eq 1 ]] && echo "qwen3_vl_8b only" || echo "qwen3_vl_8b + qwen3_vl_4b" )"
echo "================================================================"

run_vlm_v2_sharded() {
  local policy_tag="$1"
  local bundle_dir="$2"
  local vlm_tag="$3"
  local model_dir="$4"
  local batch_size="$5"
  local vout="$OUT_DIR/vlm_${policy_tag}_${vlm_tag}"
  local v1_ref="$V1_EVAL_DIR/vlm_${policy_tag}_${vlm_tag}"

  if [[ -f "$vout/vlm_scores.npz" && -f "$vout/vlm_index.json" ]]; then
    echo "  [cached] ${policy_tag}/${vlm_tag} (v2) -> $vout"
    return 0
  fi
  if [[ ! -f "$model_dir/config.json" ]]; then
    echo "  [skip] model_dir missing config.json: $model_dir"
    return 1
  fi

  local reuse_args=()
  if [[ -f "$v1_ref/vlm_scores.npz" && -f "$v1_ref/vlm_index.json" ]]; then
    reuse_args=(--reuse-judge-from "$v1_ref")
    echo "  [launch] ${policy_tag}/${vlm_tag} (prompt v2, reusing v1 direct-judge) -> $vout"
  else
    echo "  [launch] ${policy_tag}/${vlm_tag} (prompt v2, full BDDL+judge) -> $vout"
  fi

  local pids=()
  local logs=()
  for ((si = 0; si < N_GPUS; si++)); do
    local gpu="${GPU_ARR[$si]}"
    local slog="$LOG_ROOT/libero10_vlmv2_${TAG}_${policy_tag}_${vlm_tag}_shard${si}.log"
    logs+=("$slog")
    CUDA_VISIBLE_DEVICES="$gpu" "$EVAL_PY" -u -m scripts.libero_long.extract_libero_vlm_scores \
      --bundle "$bundle_dir" \
      --output "$vout" \
      --model-dir "$model_dir" \
      --prompt-version v2 \
      --decision-stride "$DECISION_STRIDE" \
      --batch-size "$batch_size" \
      --shard-idx "$si" \
      --num-shards "$N_GPUS" \
      "${reuse_args[@]}" \
      >"$slog" 2>&1 &
    pids+=("$!")
  done

  local failed=0
  for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
      echo "ERROR: VLM v2 shard ${idx} failed! Tail of ${logs[$idx]}:" >&2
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
      --prompt-version v2 \
      --decision-stride "$DECISION_STRIDE" \
      "${reuse_args[@]}" \
      --merge-only
  fi
}

VLM_SPECS=("qwen3_vl_8b|$QWEN8B_DIR|16")
if [[ "$ONLY_8B" -eq 0 ]]; then
  VLM_SPECS+=("qwen3_vl_4b|$QWEN4B_DIR|24")
fi

PRIM_VLM_ARGS=()
SEC_VLM_ARGS=()
for spec in "${VLM_SPECS[@]}"; do
  IFS='|' read -r vtag mdir bs <<< "$spec"
  if run_vlm_v2_sharded "pi05" "$PI05_DIR/bundle" "$vtag" "$mdir" "$bs"; then
    PRIM_VLM_ARGS+=("${vtag}=$OUT_DIR/vlm_pi05_${vtag}")
  fi
  if run_vlm_v2_sharded "pi0" "$PI0_DIR/bundle" "$vtag" "$mdir" "$bs"; then
    SEC_VLM_ARGS+=("${vtag}=$OUT_DIR/vlm_pi0_${vtag}")
  fi
done

echo "=== Running Full-1000 & Official-500 Benchmark Evaluations on Prompt v2 ==="
EVAL_FULL_CMD=(
  "$EVAL_PY" -u -m scripts.libero_long.eval_libero10_benchmark
  --primary-name pi05
  --primary-bundle "$PI05_DIR/bundle"
  --primary-run-roots "$PI05_DIR"
  --primary-vlm "${PRIM_VLM_ARGS[@]}"
  --secondary-name pi0
  --secondary-bundle "$PI0_DIR/bundle"
  --secondary-run-roots "$PI0_DIR"
  --secondary-vlm "${SEC_VLM_ARGS[@]}"
  --output "$OUT_DIR/results_full"
  --alphas 0.05 0.10
  --device cuda
)

if [[ "$SKIP_PASS1_SLICE" -eq 0 && "$N_GPUS" -ge 2 ]]; then
  EVAL_P1_CMD=(
    "$EVAL_PY" -u -m scripts.libero_long.eval_libero10_benchmark
    --primary-name pi05
    --primary-bundle "$PI05_DIR/bundle"
    --primary-run-roots "$PI05_DIR"
    --primary-vlm "${PRIM_VLM_ARGS[@]}"
    --secondary-name pi0
    --secondary-bundle "$PI0_DIR/bundle"
    --secondary-run-roots "$PI0_DIR"
    --secondary-vlm "${SEC_VLM_ARGS[@]}"
    --output "$OUT_DIR/results_official500"
    --alphas 0.05 0.10
    --max-seed 50
    --device cuda
  )
  LOG_FULL="$LOG_ROOT/libero10_vlmv2_${TAG}_eval_full.log"
  LOG_P1="$LOG_ROOT/libero10_vlmv2_${TAG}_eval_official500.log"
  CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "${EVAL_FULL_CMD[@]}" >"$LOG_FULL" 2>&1 &
  PID_FULL="$!"
  CUDA_VISIBLE_DEVICES="${GPU_ARR[1]}" "${EVAL_P1_CMD[@]}" >"$LOG_P1" 2>&1 &
  PID_P1="$!"
  wait "$PID_FULL"
  wait "$PID_P1"
else
  CUDA_VISIBLE_DEVICES="${GPU_ARR[0]}" "${EVAL_FULL_CMD[@]}"
fi

if [[ -f "$V1_EVAL_DIR/results_full/libero10_benchmark_summary.json" && -f "$OUT_DIR/results_full/libero10_benchmark_summary.json" ]]; then
  echo "=== Prompt v1 vs Prompt v2 Direct Comparison (Full-1000) ==="
  "$EVAL_PY" - "$V1_EVAL_DIR/results_full/libero10_benchmark_summary.json" "$OUT_DIR/results_full/libero10_benchmark_summary.json" <<'PY'
import json, sys
v1 = json.load(open(sys.argv[1]))
v2 = json.load(open(sys.argv[2]))
for role in ("primary", "secondary"):
    p1, p2 = v1[role], v2[role]
    pname = p2["policy_name"]
    print(f"\n--- Policy: {pname} ---")
    for vtag in sorted(p2["perception_vlm_bddl"].keys()):
        if vtag not in p1["perception_vlm_bddl"]:
            continue
        o1, o2 = p1["perception_vlm_bddl"][vtag]["overall"], p2["perception_vlm_bddl"][vtag]["overall"]
        pr1, pr2 = p1["perception_vlm_bddl"][vtag]["post_release"], p2["perception_vlm_bddl"][vtag]["post_release"]
        mkey = f"ours_bb_{vtag}"
        m1_p1 = p1["test1_monitors"]["protocol_1_all10"][mkey]["alpha_0.05"]["full_physical_minus_global"]["mean_gain_frac"] * 100
        m2_p1 = p2["test1_monitors"]["protocol_1_all10"][mkey]["alpha_0.05"]["full_physical_minus_global"]["mean_gain_frac"] * 100
        m1_2a = p1["test1_monitors"]["protocol_2a_5to5"][mkey]["alpha_0.05"]["full_physical_minus_global"]["mean_gain_frac"] * 100
        m2_2a = p2["test1_monitors"]["protocol_2a_5to5"][mkey]["alpha_0.05"]["full_physical_minus_global"]["mean_gain_frac"] * 100
        f1_2b = p1["test1_monitors"]["protocol_2b_zs_5to5"][mkey]["alpha_0.05"]["full_physical"]["realized_fpr"] * 100
        f2_2b = p2["test1_monitors"]["protocol_2b_zs_5to5"][mkey]["alpha_0.05"]["full_physical"]["realized_fpr"] * 100
        c1 = p1["closed_loop_protocol1_all10"]["alpha_0.10"]["R_60"][f"{mkey}__vlm_gate"]
        c2 = p2["closed_loop_protocol1_all10"]["alpha_0.10"]["R_60"][f"{mkey}__vlm_gate"]
        print(
            f"  {vtag:12s} | AUROC {o1['auroc']:.3f}->{o2['auroc']:.3f} (PR {pr1['auroc']:.3f}->{pr2['auroc']:.3f}) | "
            f"F1 {o1['f1']:.3f}->{o2['f1']:.3f} | P1 dG {m1_p1:+.2f}->{m2_p1:+.2f} | "
            f"P2A dG {m1_2a:+.2f}->{m2_2a:+.2f} | P2B FPR {f1_2b:.1f}%->{f2_2b:.1f}% | "
            f"CL_gate {c1['pooled_throughput_per_hour']:.2f}->{c2['pooled_throughput_per_hour']:.2f}/hr"
        )
PY
fi

echo "=== LIBERO-10 Prompt v2 Re-Evaluation COMPLETE: $OUT_DIR ==="
