#!/usr/bin/env bash
# Live Online Closed-Loop MuJoCo LIBERO-10 Execution & Recovery Benchmark Launcher
#
# Runs genuine paired budget-constrained (B = 2.0H = 1,040 steps, R = 60 reset overhead)
# sessions LIVE in MuJoCo LIBERO-10 with a frozen LeRobot VLA on SIM_GPU (default 0)
# and a dedicated-GPU zero-shot Qwen3-VL HTTP microservice on VLM_GPU (default 1):
#   1. Calibrates & saves frozen 148-D Franka grasp MLP (Train-5 only) + conformal
#      cutoffs (global_timer, no_vlm_grasp_stage, full_physical, direct_vlm_judge).
#   2. Starts and health-checks serve_libero_vlm.py on VLM_GPU BEFORE starting sim.
#   3. Runs paired live MuJoCo sessions with atomic per-session resume checkpoints.
#
# Usage:
#   # Fast smoke test (2 sessions/task x 5 Held-Out-5 tasks = 10 paired sessions, ~12-15 min):
#   nohup bash scripts/run_libero10_live_closed_loop.sh \
#     --tag 20261204_overnight --policy pi0 --vlm qwen3_vl_8b --prompt-version v2 --smoke \
#     >/gs/bs/tga-shinoda/felid/robocasa_logs/eval/libero10_live_smoke_master.log 2>&1 &
#
#   # Powered full run (16 sessions/task x 5 Held-Out-5 tasks = 80 paired sessions, ~1.5-2 hr):
#   nohup bash scripts/run_libero10_live_closed_loop.sh \
#     --tag 20261204_overnight --policy pi0 --vlm qwen3_vl_8b --prompt-version v2 \
#     --sessions-per-task 16 \
#     >/gs/bs/tga-shinoda/felid/robocasa_logs/eval/libero10_live_full_master.log 2>&1 &
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STORAGE_BS="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
ROLLOUT_ROOT="${ROBOCASA_ROLLOUT_ROOT:-$STORAGE_BS/robocasa_rollouts}/libero10"
LOG_ROOT="${ROBOCASA_LOG_ROOT:-$STORAGE_BS/robocasa_logs}/eval"
mkdir -p "$LOG_ROOT"

EVAL_PY="${EVAL_PY:-$STORAGE_BS/envs/xiaomi_robotics_1_robocasa365/bin/python}"
LIBERO_PY="${LIBERO_PY:-$STORAGE_BS/envs/robocerebra-pi0/bin/python}"
LIBERO_ROOT="${LIBERO_ROOT:-/gs/fs/tga-shinoda/felid/RoboCerebra/LIBERO}"

QWEN4B_DIR="${QWEN3_VL_4B_DIR:-$STORAGE_BS/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"
QWEN8B_DIR="${QWEN3_VL_8B_DIR:-$STORAGE_BS/robocasa_checkpoints/vlm_scaling/qwen3_vl_8b}"

export HF_HOME="${HF_HOME:-$STORAGE_BS/hf_home}"
export WANDB_MODE=disabled
export WANDB_DISABLED=true
export WANDB_ENABLED=0
export NO_ALBUMENTATIONS_UPDATE=1
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

TAG="20261204_overnight"
POLICY="pi0"
GRASP_POLICY=""
VLM_TAG="qwen3_vl_8b"
PROMPT_VERSION="v2"
CAL_SPLIT="heldout5"
TASK_SPLIT="heldout5"
ALPHA="0.10"
SESSIONS_PER_TASK=16
SMOKE=0
SIM_GPU="0"
VLM_GPU="1"
VLM_PORT="18420"
SEED_BASE="50000"
RESET_OVERHEAD="60"
BUDGET_MULT="2.0"
EVAL_DIR=""
OUT_DIR=""
SAME_INIT_FLAG=()
NO_COMPILE_FLAG=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --policy) POLICY="$2"; shift 2 ;;
    --grasp-policy) GRASP_POLICY="$2"; shift 2 ;;
    --vlm) VLM_TAG="$2"; shift 2 ;;
    --prompt-version) PROMPT_VERSION="$2"; shift 2 ;;
    --cal-split) CAL_SPLIT="$2"; shift 2 ;;
    --task-split) TASK_SPLIT="$2"; shift 2 ;;
    --alpha) ALPHA="$2"; shift 2 ;;
    --sessions-per-task) SESSIONS_PER_TASK="$2"; shift 2 ;;
    --smoke) SMOKE=1; SESSIONS_PER_TASK=2; shift ;;
    --sim-gpu) SIM_GPU="$2"; shift 2 ;;
    --vlm-gpu) VLM_GPU="$2"; shift 2 ;;
    --vlm-port) VLM_PORT="$2"; shift 2 ;;
    --seed-base) SEED_BASE="$2"; shift 2 ;;
    --reset-overhead) RESET_OVERHEAD="$2"; shift 2 ;;
    --budget-mult) BUDGET_MULT="$2"; shift 2 ;;
    --eval-dir) EVAL_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --same-init-on-retry) SAME_INIT_FLAG=(--same-init-on-retry); shift ;;
    --no-compile) NO_COMPILE_FLAG=(--no-compile); shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

GRASP_POLICY="${GRASP_POLICY:-$POLICY}"
if [[ "$VLM_TAG" == "qwen3_vl_8b" ]]; then
  VLM_MODEL_DIR="$QWEN8B_DIR"
elif [[ "$VLM_TAG" == "qwen3_vl_4b" ]]; then
  VLM_MODEL_DIR="$QWEN4B_DIR"
else
  echo "ERROR: Unsupported --vlm '$VLM_TAG' (expected qwen3_vl_8b or qwen3_vl_4b)" >&2
  exit 2
fi

if [[ -z "$EVAL_DIR" ]]; then
  if [[ "$PROMPT_VERSION" == "v2" ]]; then
    EVAL_DIR="$ROLLOUT_ROOT/eval_${TAG}_vlmv2"
  else
    EVAL_DIR="$ROLLOUT_ROOT/eval_${TAG}"
  fi
fi

GRASP_BUNDLE="$ROLLOUT_ROOT/libero10_${GRASP_POLICY}_${TAG}/bundle"
CAL_BUNDLE="$ROLLOUT_ROOT/libero10_${POLICY}_${TAG}/bundle"
CAL_VLM_DIR="$EVAL_DIR/vlm_${POLICY}_${VLM_TAG}"

RUN_KIND="$( [[ "$SMOKE" -eq 1 ]] && echo "smoke" || echo "live${SESSIONS_PER_TASK}" )"
ALPHA_TAG="a${ALPHA//./}"
BUD_TAG="b${BUDGET_MULT//./}H"
OUT_DIR="${OUT_DIR:-$ROLLOUT_ROOT/live_cl_${POLICY}_g${GRASP_POLICY}_${VLM_TAG}_${PROMPT_VERSION}_${CAL_SPLIT}_${ALPHA_TAG}_${BUD_TAG}_${RUN_KIND}_${TAG}}"
CALIB_DIR="$OUT_DIR/calib"
mkdir -p "$OUT_DIR" "$CALIB_DIR"

for req_bin in "$EVAL_PY" "$LIBERO_PY"; do
  if [[ ! -x "$req_bin" ]]; then
    echo "ERROR: Python binary not found: $req_bin" >&2
    exit 1
  fi
done
if [[ ! -f "$GRASP_BUNDLE/perception_index.json" || ! -f "$CAL_BUNDLE/perception_index.json" ]]; then
  echo "ERROR: Missing rollout bundles ($GRASP_BUNDLE or $CAL_BUNDLE)" >&2
  exit 1
fi
if [[ ! -f "$CAL_VLM_DIR/vlm_scores.npz" || ! -f "$CAL_VLM_DIR/vlm_index.json" ]]; then
  echo "ERROR: Missing calibration VLM bundle: $CAL_VLM_DIR (run run_libero10_vlm_v2.sh first if using --prompt-version v2)" >&2
  exit 1
fi

echo "================================================================"
echo "LIBERO-10 Live Online Closed-Loop MuJoCo Benchmark"
echo "  Repo:            $REPO_ROOT ($(git rev-parse --short HEAD))"
echo "  Policy:          $POLICY (grasp trained on $GRASP_POLICY Train-5)"
echo "  VLM:             $VLM_TAG ($PROMPT_VERSION) -> $VLM_MODEL_DIR"
echo "  Cal split:       $CAL_SPLIT (alpha=$ALPHA) | Live tasks: $TASK_SPLIT"
echo "  Sessions/task:   $SESSIONS_PER_TASK | Budget: ${BUDGET_MULT}H | R=$RESET_OVERHEAD"
echo "  GPUs / Port:     SIM_GPU=$SIM_GPU | VLM_GPU=$VLM_GPU | VLM_PORT=$VLM_PORT"
echo "  Output dir:      $OUT_DIR"
echo "================================================================"

# Step 1: Fit frozen 148-D Franka grasp MLP + conformal cutoffs (cached if already built)
if [[ ! -f "$CALIB_DIR/libero_online_config.json" || ! -f "$CALIB_DIR/libero_online_weights.npz" ]]; then
  echo "=== Step 1: Calibrating frozen LIBERO-10 online monitor bundle ==="
  CUDA_VISIBLE_DEVICES="$VLM_GPU" "$EVAL_PY" -u -m scripts.libero_long.run_live_closed_loop_libero10 \
    --mode calibrate \
    --grasp-bundle "$GRASP_BUNDLE" \
    --cal-bundle "$CAL_BUNDLE" \
    --cal-vlm "$CAL_VLM_DIR" \
    --output-dir "$CALIB_DIR" \
    --alpha "$ALPHA" \
    --cal-split "$CAL_SPLIT" \
    --prompt-version "$PROMPT_VERSION" \
    --device cuda
else
  echo "=== Step 1: Reusing existing calibration bundle -> $CALIB_DIR ==="
fi

# Step 2: Start & verify dedicated-GPU VLM HTTP microservice BEFORE launching simulator
VLM_LOG="$LOG_ROOT/libero10_live_vlm_server_${POLICY}_${VLM_TAG}_p${VLM_PORT}_${TAG}.log"
VLM_PID=""
cleanup() {
  if [[ -n "$VLM_PID" ]] && kill -0 "$VLM_PID" 2>/dev/null; then
    echo "Stopping VLM HTTP server (PID=$VLM_PID)..."
    kill "$VLM_PID" 2>/dev/null || true
    wait "$VLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "=== Step 2: Starting VLM HTTP server on GPU $VLM_GPU port $VLM_PORT (log: $VLM_LOG) ==="
CUDA_VISIBLE_DEVICES="$VLM_GPU" "$EVAL_PY" -u -m scripts.libero_long.serve_libero_vlm \
  --model-dir "$VLM_MODEL_DIR" \
  --host 127.0.0.1 \
  --port "$VLM_PORT" \
  >"$VLM_LOG" 2>&1 &
VLM_PID="$!"

READY=0
for ((w = 0; w < 90; w++)); do
  if ! kill -0 "$VLM_PID" 2>/dev/null; then
    echo "ERROR: VLM HTTP server exited prematurely! Tail of $VLM_LOG:" >&2
    tail -n 40 "$VLM_LOG" >&2 || true
    exit 1
  fi
  if "$LIBERO_PY" -c "import urllib.request, json; op = urllib.request.build_opener(urllib.request.ProxyHandler({})); d = json.loads(op.open('http://127.0.0.1:${VLM_PORT}/health', timeout=2).read()); assert d.get('status') == 'ok'" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 2
done
if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: VLM HTTP server did not become healthy within 180s! Tail of $VLM_LOG:" >&2
  tail -n 40 "$VLM_LOG" >&2 || true
  exit 1
fi
echo "VLM HTTP server healthy on http://127.0.0.1:${VLM_PORT} (PID=$VLM_PID)"

# Step 3: Run paired live closed-loop MuJoCo sessions on SIM_GPU
echo "=== Step 3: Running live paired MuJoCo LIBERO-10 sessions on GPU $SIM_GPU ==="
CUDA_VISIBLE_DEVICES="$SIM_GPU" "$LIBERO_PY" -u -m scripts.libero_long.run_live_closed_loop_libero10 \
  --mode run \
  --calib-dir "$CALIB_DIR" \
  --output-dir "$OUT_DIR" \
  --model-family "$POLICY" \
  --libero-root "$LIBERO_ROOT" \
  --vlm-url "http://127.0.0.1:${VLM_PORT}" \
  --prompt-version "$PROMPT_VERSION" \
  --task-split "$TASK_SPLIT" \
  --sessions-per-task "$SESSIONS_PER_TASK" \
  --budget-mult "$BUDGET_MULT" \
  --reset-overhead-steps "$RESET_OVERHEAD" \
  --seed-base "$SEED_BASE" \
  --device cuda \
  "${SAME_INIT_FLAG[@]}" \
  "${NO_COMPILE_FLAG[@]}"

echo "=== LIBERO-10 Live Online Closed-Loop COMPLETE: $OUT_DIR/live_closed_loop_summary.json ==="
