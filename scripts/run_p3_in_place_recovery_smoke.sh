#!/usr/bin/env bash
# Stage 2 (P3): Live In-Place Subgoal Recovery Smoke Test on Frozen XR-1.
#
# Compares 3 exact-paired live arms on 3 unseen tasks (BreadSelection, KettleBoiling,
# WaffleReheat) with ZERO privileged simulator state & 100% automated LLM task graphs:
#   1. unmonitored: standard frozen XR-1
#   2. ours_blackbox_gated: Test-1 + Test-2 abort-and-retry
#   3. ours_blackbox_in_place_reprompt: Test-1 + Test-2 -> bounded in-place subgoal
#      re-prompting using the exact unverified LLM task-graph subgoal (preserving
#      already-completed subtasks), with clean fallback to abort-and-retry if unverified.
#
# Defaults: 4 sessions/task (12 exact-paired sessions), alpha=0.10, B=2.0H, R=60 steps (3s).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

STORAGE="${STORAGE_BS:-/gs/bs/tga-shinoda/felid}"
TS="$(date +%Y%m%d_%H%M%S)"

export LIVE_TASKS="${LIVE_TASKS:-BreadSelection KettleBoiling WaffleReheat}"
export LIVE_ARMS="${LIVE_ARMS:-unmonitored ours_blackbox_gated ours_blackbox_in_place_reprompt}"
export NUM_SESSIONS="${NUM_SESSIONS:-4}"
export BUDGET_MULT="${BUDGET_MULT:-2.0}"
export ALPHA="${ALPHA:-0.10}"
export RESET_OVERHEAD_STEPS="${RESET_OVERHEAD_STEPS:-60}"
export REPROMPT_MAX_STEPS="${REPROMPT_MAX_STEPS:-480}"
export SEED_BASE="${SEED_BASE:-4200007}"
export PILOT_OUT_DIR="${PILOT_OUT_DIR:-$STORAGE/robocasa_rollouts/safe/xr1_p3_in_place_smoke_${TS}}"

exec bash "$REPO/scripts/run_xr1_live_closed_loop_step3b.sh"
