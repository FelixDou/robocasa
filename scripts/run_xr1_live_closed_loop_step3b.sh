#!/usr/bin/env bash
# Step 3B: Live Online Closed-Loop XR-1 + Qwen3-VL Execution & Real-Time Latency Benchmark.
#
# Runs genuine closed-loop fixed-budget (2.0H) abort-and-retry sessions LIVE on
# 4 held-out unseen tasks (KettleBoiling, BreadSelection, WaffleReheat, SearingMeat)
# with:
#   - Frozen XR-1 policy server (black-box, collect_safe_features=False)
#   - Frozen Train-10 148-D black-box grasp MLP (pure NumPy, ~0.05 ms)
#   - Live automated LLM-graph Qwen3-VL-4B-Instruct verifier (bfloat16)
#   - Live Train-10 calibrated channel-aligned Test-1 alarm + Test-2 vlm_logit_delta gate
#
# Usage:
#   bash scripts/run_xr1_live_closed_loop_step3b.sh --smoke          # 1 session/task (~4 min on 2 GPUs)
#   PILOT_GPUS="0 1" NUM_SESSIONS=8 bash scripts/run_xr1_live_closed_loop_step3b.sh
#
# Optional overrides:
#   PILOT_GPUS     Space-separated GPU indices (default: auto-detected)
#   EGL_GPU        Optional GPU index for MuJoCo EGL if GPU 0 EGL is flaky
#   LIVE_TASKS     Space-separated tasks (default: KettleBoiling BreadSelection WaffleReheat SearingMeat)
#   NUM_SESSIONS   Sessions per task (default: 8; --smoke forces 1)
#   BUDGET_MULT    Budget in multiples of horizon (default: 2.0)
#   ALPHA          Nominal conformal FPR (default: 0.10)
#   PILOT_OUT_DIR  Resume into an existing run directory under /gs/bs/.../safe/
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

MODE="full"
if [[ $# -eq 1 && "$1" == "--smoke" ]]; then
  MODE="smoke"
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash $0 [--smoke]" >&2
  exit 2
fi

if [[ -n "${LIVE_TASKS:-}" ]]; then
  read -r -a TASKS <<< "$LIVE_TASKS"
else
  TASKS=(
    KettleBoiling
    BreadSelection
    WaffleReheat
    SearingMeat
  )
fi

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
CLIENT="${XR1_CLIENT_PY:-$STORAGE/envs/xiaomi_robotics_1_robocasa365/bin/python}"
SERVER="${XR1_SERVER_ENV:-$STORAGE/envs/xiaomi_robotics_1_server}/bin/python"
XR1="${XR1_SAFE_REPO:-/gs/fs/tga-shinoda/felid/robocasa_benchmark_repos/Xiaomi-Robotics-1-safe}"
MODEL="${XR1_SAFE_CHECKPOINT:-$STORAGE/robocasa_checkpoints/xiaomi_robotics_1/Xiaomi-Robotics-1-RoboCasa365-safe}"
QWEN_DIR="${QWEN3_VL_DIR:-$STORAGE/robocasa_checkpoints/lingbot_vla_v2/downloads/Qwen3-VL-4B-Instruct}"
XR1_EVAL="${XR1_EVAL_ROOT:-$STORAGE/robocasa_rollouts/safe/xr1_benchmark18_eval_20261129_093142}"
CLIENT_PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$MODE" == "smoke" ]]; then
  NUM_SESSIONS="${NUM_SESSIONS:-1}"
else
  NUM_SESSIONS="${NUM_SESSIONS:-8}"
fi
BUDGET_MULT="${BUDGET_MULT:-2.0}"
ALPHA="${ALPHA:-0.05}"
SEED_BASE="${SEED_BASE:-3900007}"
VLM_STRIDE="${VLM_STRIDE:-2}"
GATE_DELTA="${GATE_DELTA:-0.5}"
RESET_OVERHEAD_STEPS="${RESET_OVERHEAD_STEPS:-0}"
FIXED_GRACE_STEPS="${FIXED_GRACE_STEPS:-48}"
REPROMPT_MAX_STEPS="${REPROMPT_MAX_STEPS:-480}"
SESSION_START="${SESSION_START:-0}"
SESSION_END="${SESSION_END:-$NUM_SESSIONS}"

if [[ -n "${LIVE_ARMS:-}" ]]; then
  read -r -a ARMS <<< "$LIVE_ARMS"
else
  ARMS=(
    unmonitored
    global_timer
    ours_blackbox_gated
  )
fi

export HF_HOME="$STORAGE/hf_home"
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0 NO_ALBUMENTATIONS_UPDATE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Resolve GPU list
GPUS=()
if [[ -n "${PILOT_GPUS:-}" ]]; then
  read -r -a GPUS <<< "$PILOT_GPUS"
else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
NUM_SHARDS="${#GPUS[@]}"
if (( NUM_SHARDS > ${#TASKS[@]} )); then
  NUM_SHARDS="${#TASKS[@]}"
fi

LOGDIR="$STORAGE/robocasa_logs/eval"
PARENT="$STORAGE/robocasa_rollouts/safe"
mkdir -p "$LOGDIR" "$PARENT"

if [[ -n "${PILOT_OUT_DIR:-}" ]]; then
  OUT_ROOT="$PILOT_OUT_DIR"
else
  OUT_ROOT="$PARENT/xr1_live_closed_loop_${MODE}_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$OUT_ROOT"
TAG="${OUT_ROOT##*/}"
MASTER_LOG="$LOGDIR/${TAG}_master.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "=== Live Online Closed-Loop XR-1 + Qwen3-VL Benchmark ($MODE) ==="
echo "Run root:  $OUT_ROOT"
echo "Code:      $(git rev-parse --short HEAD) ($REPO)"
echo "Tasks:     ${#TASKS[@]} (${TASKS[*]})"
echo "Arms:      ${#ARMS[@]} (${ARMS[*]})"
echo "GPUs:      ${GPUS[*]:0:$NUM_SHARDS} (shards=$NUM_SHARDS)"
echo "Sessions:  [$SESSION_START,$SESSION_END)/$NUM_SESSIONS per task, budget=${BUDGET_MULT}H, R=${RESET_OVERHEAD_STEPS}st, alpha=$ALPHA, vlm_stride=$VLM_STRIDE, gate_delta=$GATE_DELTA, fixed_grace=$FIXED_GRACE_STEPS, reprompt_max=$REPROMPT_MAX_STEPS"

echo "=== Preflight online monitor unit tests ==="
env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" "$REPO/tests/test_long_horizon_online_monitor.py" -v

BUNDLE_DIR="$OUT_ROOT/online_bundle"
if [[ ! -f "$BUNDLE_DIR/online_monitor_config.json" ]]; then
  echo "=== Fitting deployable Train-10 online monitor bundle (zero held-out leakage) ==="
  env PYTHONPATH="$CLIENT_PYTHONPATH" CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$CLIENT" -u \
    -m scripts.xr1_lead_time.run_live_closed_loop_xr1 \
    --mode fit-bundle \
    --xr1-features "$XR1_EVAL/features" \
    --xr1-vlm-zs "$XR1_EVAL/vlm_zeroshot_all18" \
    --alpha "$ALPHA" \
    --stage-mode grasp_and_vlm \
    --output-dir "$BUNDLE_DIR"
fi

SERVER_PIDS=()
WORKER_PIDS=()
cleanup() {
  for pid in "${WORKER_PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mapfile -t SHARD_PORTS < <("$CLIENT" - "$NUM_SHARDS" <<'PY'
import socket, sys
n = int(sys.argv[1])
socks = []
try:
    for _ in range(n):
        sk = socket.socket()
        sk.bind(("127.0.0.1", 0))
        print(sk.getsockname()[1])
        socks.append(sk)
finally:
    for sk in socks:
        sk.close()
PY
)

for ((s = 0; s < NUM_SHARDS; s++)); do
  gpu="${GPUS[$s]}"
  egl_gpu="${EGL_GPU:-$gpu}"
  port="${SHARD_PORTS[$s]}"
  server_log="$LOGDIR/${TAG}_shard${s}_server.log"
  worker_log="$LOGDIR/${TAG}_shard${s}_worker.log"
  shard_tasks=()
  for ((t = s; t < ${#TASKS[@]}; t += NUM_SHARDS)); do
    shard_tasks+=("${TASKS[$t]}")
  done
  echo "Shard $s: GPU=$gpu egl_GPU=$egl_gpu port=$port tasks=(${shard_tasks[*]})"

  (
    cd "$XR1"
    exec env CUDA_VISIBLE_DEVICES="$gpu" "$SERVER" -u deploy/server.py \
      --model "$MODEL" --host 127.0.0.1 --port "$port"
  ) >"$server_log" 2>&1 &
  spid=$!
  SERVER_PIDS+=("$spid")

  (
    deadline=$((SECONDS + 1800))
    until grep -q 'Model loaded' "$server_log" && "$CLIENT" -c \
      'import socket,sys; socket.create_connection(("127.0.0.1",int(sys.argv[1])),2).close()' "$port" 2>/dev/null; do
      if ! kill -0 "$spid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "Shard $s: XR-1 server failed to become ready" >&2
        tail -40 "$server_log" >&2 || true
        exit 1
      fi
      sleep 5
    done
    echo "Shard $s: XR-1 server ready on port $port"
    env PYTHONPATH="$CLIENT_PYTHONPATH" PYTHONFAULTHANDLER=1 CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$egl_gpu" \
      "$CLIENT" -u -m scripts.xr1_lead_time.run_live_closed_loop_xr1 \
      --mode run-live \
      --bundle-dir "$BUNDLE_DIR" \
      --tasks "${shard_tasks[@]}" \
      --arms "${ARMS[@]}" \
      --num-sessions "$NUM_SESSIONS" \
      --session-start "$SESSION_START" \
      --session-end "$SESSION_END" \
      --budget-mult "$BUDGET_MULT" \
      --reset-overhead-steps "$RESET_OVERHEAD_STEPS" \
      --seed-base "$SEED_BASE" \
      --host 127.0.0.1 \
      --port "$port" \
      --vlm-stride "$VLM_STRIDE" \
      --gate-delta "$GATE_DELTA" \
      --fixed-grace-steps "$FIXED_GRACE_STEPS" \
      --reprompt-max-steps "$REPROMPT_MAX_STEPS" \
      --qwen-model-dir "$QWEN_DIR" \
      --xr1-model-dir "$MODEL" \
      --output-dir "$OUT_ROOT"
  ) >"$worker_log" 2>&1 &
  WORKER_PIDS+=("$!")
done

FAIL=0
for ((s = 0; s < NUM_SHARDS; s++)); do
  if ! wait "${WORKER_PIDS[$s]}"; then
    echo "FAIL: shard $s failed; inspect $LOGDIR/${TAG}_shard${s}_worker.log" >&2
    FAIL=1
  else
    echo "PASS: shard $s completed"
  fi
done

for spid in "${SERVER_PIDS[@]}"; do kill "$spid" 2>/dev/null || true; done
wait "${SERVER_PIDS[@]}" 2>/dev/null || true
trap - EXIT

if (( FAIL != 0 )); then
  exit 1
fi

env PYTHONPATH="$CLIENT_PYTHONPATH" "$CLIENT" -u -m scripts.xr1_lead_time.run_live_closed_loop_xr1 \
  --mode summarize \
  --output-dir "$OUT_ROOT"

echo "All live shards done: $OUT_ROOT"
