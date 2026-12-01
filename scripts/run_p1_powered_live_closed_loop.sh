#!/usr/bin/env bash
# Stage 3 (P1): Powered Live Closed-Loop XR-1 + Qwen3-VL Ablation Study.
#
# Runs 64 exact-paired live sessions across ALL 8 unseen Held-Out tasks
# (BENCHMARK18_HELDOUT_TASKS), at alpha=0.10 (where Test-2 VLM deferral actively rescues
# false aborts), with realistic physical reset overhead R=60 steps (3.0 s), comparing
# 6 exact-paired arms on identical unseen seed streams:
#   1. unmonitored
#   2. global_timer (G)
#   3. grasp_stage_only (zero-VLM 148-D kinematic stage clock ablation)
#   4. ours_blackbox_ungated (Test-1 physical monitor without Test-2 gate)
#   5. ours_blackbox_fixed_grace (Test-1 + blind 48-step fixed grace period control)
#   6. ours_blackbox_gated (Test-1 + selective Test-2 vlm_logit_delta recovery gate)
# Set INCLUDE_IN_PLACE=1 to also include ours_blackbox_in_place_reprompt as a 7th arm.
#
# 100% session-level atomic-resumable via PILOT_OUT_DIR=<existing_dir>.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
TS="$(date +%Y%m%d_%H%M%S)"

DEFAULT_ARMS="unmonitored global_timer grasp_stage_only ours_blackbox_ungated ours_blackbox_fixed_grace ours_blackbox_gated"
if [[ "${INCLUDE_IN_PLACE:-1}" == "1" ]]; then
  DEFAULT_ARMS="${DEFAULT_ARMS} ours_blackbox_in_place_reprompt"
fi

# Horizon-balanced snake ordering across 2 GPUs (11850 vs 11400 steps) and 4 GPUs (5400-6000 steps)
export LIVE_TASKS="${LIVE_TASKS:-SearingMeat WaffleReheat PackIdenticalLunches WashFruitColander KettleBoiling BreadSelection StackBowlsCabinet ArrangeTea}"
export LIVE_ARMS="${LIVE_ARMS:-$DEFAULT_ARMS}"
export NUM_SESSIONS="${NUM_SESSIONS:-8}"
export BUDGET_MULT="${BUDGET_MULT:-2.0}"
export ALPHA="${ALPHA:-0.10}"
export RESET_OVERHEAD_STEPS="${RESET_OVERHEAD_STEPS:-60}"
export FIXED_GRACE_STEPS="${FIXED_GRACE_STEPS:-48}"
export REPROMPT_MAX_STEPS="${REPROMPT_MAX_STEPS:-480}"
export SEED_BASE="${SEED_BASE:-4500007}"
export PILOT_OUT_DIR="${PILOT_OUT_DIR:-$STORAGE/robocasa_rollouts/safe/xr1_p1_powered_live_${TS}}"

exec bash "$REPO/scripts/run_xr1_live_closed_loop_step3b.sh"
