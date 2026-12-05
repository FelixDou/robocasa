#!/usr/bin/env bash
# Phase A of docs/recovery_harvest_finetune_plan.md: recoverability at the Hide-and-Seek + P alarm.
#   export | score | plan | start | resume | status | analyze | audit | decide | segments | segments-status | r1
#   r2-probe | r2-probe-restore | r2-self-replay | r2-self-replay-diag | r2-transfer | r2-gate | r2-status | r2-analyze | r2-export
# audit/decide are step R0 of the redesign (failure audit; simulator only, no policy server).
# segments/r1 are step R1 (human-demo expert segments; CPU simulator replay, then a join with R0).
# r2-* are step R2 (expert recoveries): control probe and the two executor checks (simulator only),
# then Gate R (ladder workers: simulator GPU + XR-1 server GPU + port each).
# export and score are CPU-only (SAFE env). start/resume reuse the ladder worker
# (one XR-1 server GPU + one simulator GPU + one port per worker).
set -euo pipefail
action=${1:-status}
case "$action" in export|score|plan|start|resume|status|analyze|audit|decide|segments|segments-status|r1|\
  r2-probe|r2-probe-restore|r2-self-replay|r2-self-replay-diag|r2-transfer|r2-gate|r2-status|r2-analyze|r2-export) ;; *)
  echo "Usage: $0 {export|score|plan|start|resume|status|analyze|audit|decide|segments|segments-status|r1|r2-probe|r2-probe-restore|r2-self-replay|r2-self-replay-diag|r2-transfer|r2-gate|r2-status|r2-analyze|r2-export}"; exit 1 ;; esac

export STORAGE_BS=${STORAGE_BS:-/gs/bs/tga-shinoda/felid}
export ROBOCASA_REPO=${ROBOCASA_REPO:-/gs/fs/tga-shinoda/felid/robocasa}
export SAFE_PY=${SAFE_PY:-$STORAGE_BS/envs/vla_safe/bin/python}
export XR1_CLIENT_ENV=${XR1_CLIENT_ENV:-$STORAGE_BS/envs/xiaomi_robotics_1_robocasa365}
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ENABLED=0
# Inputs (defaults: the Amendment 2 run, the E1 lead calibration and the ladder v2 pilot).
export AMEND2_ROOT=${AMEND2_ROOT:-$STORAGE_BS/robocasa_checkpoints/safe/xr1_amend2_hide_and_seek_20261022_214209}
export E1_OUT=${E1_OUT:-$STORAGE_BS/robocasa_rollouts/safe/xr1_lead_calibration_20261020_001108/lead_analysis}
export ALARM_SOURCE_ROOT=${ALARM_SOURCE_ROOT:-$STORAGE_BS/robocasa_rollouts/recovery/xr1_ladder_v2_pilot_20261017_164537}
export ALARM_K=${ALARM_K:-8}
export ALARM_OFFSETS=${ALARM_OFFSETS:-"8 16"}
# Fixed branch budget (fraction of the time limit), independent of the alarm's clock.
export ALARM_BUDGET_MODE=${ALARM_BUDGET_MODE:-fixed_fraction}
export ALARM_BUDGET_FRACTION=${ALARM_BUDGET_FRACTION:-0.5}
export LADDER_GPU_PAIRS=${LADDER_GPU_PAIRS:-"0:1 2:3"}
export LADDER_PORT_BASE=${LADDER_PORT_BASE:-10380}
latest="$STORAGE_BS/robocasa_rollouts/recovery/xr1_alarm_phaseA_latest.env"
log_dir="$STORAGE_BS/robocasa_logs/eval"
mkdir -p "$log_dir"
cd "$ROBOCASA_REPO"
# shellcheck disable=SC2206
sources=(${ALARM_SOURCE_RUNS:-"$ALARM_SOURCE_ROOT"/shard*})
# shellcheck disable=SC2206
offsets=($ALARM_OFFSETS)

cpu_env() { export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8; }

if [[ "$action" == export ]]; then
  export ALARM_SPEC=${ALARM_SPEC:-$STORAGE_BS/robocasa_checkpoints/safe/hs_p_alarm_spec_$(date +%Y%m%d_%H%M%S)}
  [[ ! -e "$ALARM_SPEC" ]] || { echo "ALARM_SPEC exists: $ALARM_SPEC"; exit 1; }
  cpu_env
  log="$log_dir/$(basename "$ALARM_SPEC")_export.log"
  reuse=()
  # Detectors trained by an earlier export (its detectors/ dir) skip retraining.
  [[ -z "${ALARM_REUSE_DETECTORS:-}" ]] || reuse=(--reuse-detectors "$ALARM_REUSE_DETECTORS")
  PYTHONPATH="$ROBOCASA_REPO" nohup nice -n 10 "$SAFE_PY" -u -m robocasa.recovery.hs_p_alarm export "${reuse[@]}" \
    --amendment-scores-dir "$AMEND2_ROOT/scores" --reference-cohort confirmatory_test \
    --e1-calibration "$E1_OUT/calibration_predictions.jsonl" \
    --hs-calibration-scores "$AMEND2_ROOT/scores/lead_calibration_predictions.jsonl" \
    --hs-result "$AMEND2_ROOT/confirm_hide_and_seek.json" --output-dir "$ALARM_SPEC" > "$log" 2>&1 &
  echo "export pid=$! log=$log ALARM_SPEC=$ALARM_SPEC"
  exit 0
fi

if [[ "$action" == score ]]; then
  : "${ALARM_SPEC:?set ALARM_SPEC to the export output}"
  grep -q '"kind": "hs_p_alarm_spec"' "$ALARM_SPEC/alarm_spec.json" || { echo "No spec in $ALARM_SPEC"; exit 1; }
  export ALARM_ROOT=${ALARM_ROOT:-$STORAGE_BS/robocasa_rollouts/recovery/xr1_alarm_phaseA_$(date +%Y%m%d_%H%M%S)}
  mkdir -p "$ALARM_ROOT"
  cpu_env
  PYTHONPATH="$ROBOCASA_REPO" nice -n 10 "$SAFE_PY" -u -m robocasa.recovery.hs_p_alarm score-ladder \
    --spec-dir "$ALARM_SPEC" --run-dir "${sources[@]}" --output "$ALARM_ROOT/alarms.jsonl" \
    2>&1 | tee "$log_dir/$(basename "$ALARM_ROOT")_score.log"
  for name in STORAGE_BS ROBOCASA_REPO ALARM_SPEC ALARM_ROOT ALARM_SOURCE_ROOT ALARM_K ALARM_OFFSETS ALARM_BUDGET_MODE ALARM_BUDGET_FRACTION LADDER_GPU_PAIRS LADDER_PORT_BASE; do
    printf 'export %s=%q\n' "$name" "${!name}"
  done > "$ALARM_ROOT/run.env"
  printf 'export ALARM_SOURCE_RUNS=%q\n' "${sources[*]}" >> "$ALARM_ROOT/run.env"
  cp "$ALARM_ROOT/run.env" "$latest"
  echo "ALARM_ROOT=$ALARM_ROOT"
  exit 0
fi

[[ -n "${ALARM_ROOT:-}" ]] || source "$latest"
# shellcheck disable=SC2206
sources=(${ALARM_SOURCE_RUNS:-"$ALARM_SOURCE_ROOT"/shard*})
alarms="$ALARM_ROOT/alarms.jsonl"
branch_root="$ALARM_ROOT/branches"
module=robocasa.recovery.alarm_branching
py="$XR1_CLIENT_ENV/bin/python"

if [[ "$action" == plan ]]; then
  exec "$py" -m "$module" plan --source-run "${sources[@]}" --alarms "$alarms" \
    --k-branches "$ALARM_K" --offsets "${offsets[@]}" \
    --budget-mode "$ALARM_BUDGET_MODE" --budget-fraction "$ALARM_BUDGET_FRACTION"
fi
if [[ "$action" == status ]]; then
  echo "ALARM_ROOT=$ALARM_ROOT"
  for shard in "$branch_root"/shard*; do
    echo "== $(basename "$shard")"
    test -f "$shard/status.json" && cat "$shard/status.json" || echo "no status yet"
    test -f "$shard/errors.jsonl" && echo "errors: $(wc -l < "$shard/errors.jsonl")"
    test -f "$shard/worker_failure.json" && { echo "WORKER FAILED:"; cat "$shard/worker_failure.json"; }
  done
  exit 0
fi
if [[ "$action" == analyze ]]; then
  exec "$py" -m "$module" analyze --run-dirs "$branch_root"/shard* --output-dir "$ALARM_ROOT/gate_a" \
    --k-branches "$ALARM_K"
fi

audit_dir="$ALARM_ROOT/r0_audit"
if [[ "$action" == audit ]]; then
  # One simulator GPU (rendering for the camera images); no policy server.
  gpu=${ALARM_AUDIT_GPU:-0}
  resume=()
  [[ ! -e "$audit_dir/audit.json" ]] || resume=(--resume)
  log="$log_dir/$(basename "$ALARM_ROOT")_r0_audit_$(date +%Y%m%d_%H%M%S).log"
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" nohup "$py" -u -m robocasa.recovery.failure_audit audit \
    --source-run "${sources[@]}" --alarms "$alarms" --branch-runs "$branch_root"/shard* \
    --output-dir "$audit_dir" "${resume[@]}" > "$log" 2>&1 &
  echo "audit pid=$! gpu=$gpu log=$log out=$audit_dir"
  exit 0
fi
if [[ "$action" == decide ]]; then
  review=()
  [[ -z "${ALARM_REVIEW:-}" ]] || review=(--review "$ALARM_REVIEW")
  exec "$py" -m robocasa.recovery.failure_audit decide --audit-dir "$audit_dir" "${review[@]}"
fi

segments_dir="$ALARM_ROOT/r1_segments"
if [[ "$action" == segments ]]; then
  # CPU only: replays the target-split human demos with upstream's labelers and our predicates.
  export ROBOCASA_DATASET_BASE=${ROBOCASA_DATASET_BASE:-$STORAGE_BS/robocasa_datasets}
  shards=${R1_SHARDS:-5}
  "$py" -c "import h5py, termcolor, tqdm, robocasa.utils.subtask_labeling" \
    || { echo "Missing upstream labeling dependencies in $py (pip install h5py termcolor tqdm)"; exit 1; }
  resume=()
  [[ ! -e "$segments_dir/index/index_manifest.json" ]] || resume=(--resume)
  mkdir -p "$segments_dir/index"
  git -C "$ROBOCASA_REPO" rev-parse HEAD > "$segments_dir/git_commit.txt"
  stamp=$(date +%Y%m%d_%H%M%S)
  # Shard 0 writes the manifest first, so the others always find it.
  for shard in $(seq 0 $((shards - 1))); do
    log="$log_dir/$(basename "$ALARM_ROOT")_r1_segments_shard${shard}_${stamp}.log"
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      PYTHONPATH="$ROBOCASA_REPO" nohup nice -n 10 "$py" -u -m robocasa.recovery.expert_segments index \
      --output-dir "$segments_dir/index" --dataset-base "$ROBOCASA_DATASET_BASE" \
      --max-episodes "${R1_MAX_EPISODES:-100}" --shard-index "$shard" --num-shards "$shards" "${resume[@]}" \
      > "$log" 2>&1 &
    echo "shard=$shard pid=$! log=$log"
    if [[ "$shard" == 0 && ${#resume[@]} == 0 ]]; then
      for _ in $(seq 1 120); do [[ -e "$segments_dir/index/index_manifest.json" ]] && break; sleep 5; done
      [[ -e "$segments_dir/index/index_manifest.json" ]] || { echo "shard 0 wrote no manifest; see $log"; exit 1; }
      resume=(--resume)
    fi
  done
  echo "out=$segments_dir/index"
  exit 0
fi
if [[ "$action" == segments-status ]]; then
  echo "index rows: $(cat "$segments_dir"/index/index*.jsonl 2>/dev/null | wc -l)"
  echo "errors: $(cat "$segments_dir"/index/errors*.jsonl 2>/dev/null | wc -l)"
  grep -h "INDEX SHARD" "$log_dir/$(basename "$ALARM_ROOT")"_r1_segments_shard*.log 2>/dev/null || true
  exit 0
fi
if [[ "$action" == r1 ]]; then
  provisional=()
  [[ -z "${R1_ALLOW_PROVISIONAL:-}" ]] || provisional=(--allow-provisional)
  exec "$py" -m robocasa.recovery.expert_segments coverage --index-dir "$segments_dir/index" \
    --audit-dir "$audit_dir" --output-dir "$segments_dir/coverage" "${provisional[@]}"
fi

r2_dir="$ALARM_ROOT/r2"
gains="$r2_dir/control_probe.json"
export ROBOCASA_DATASET_BASE=${ROBOCASA_DATASET_BASE:-$STORAGE_BS/robocasa_datasets}
if [[ "$action" == r2-probe ]]; then
  # One simulator GPU (rendering), no policy server; a few minutes.
  gpu=${R2_GPU:-0}
  mkdir -p "$r2_dir"
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" PYTHONPATH="$ROBOCASA_REPO" \
    "$py" -u -m robocasa.recovery.expert_recovery probe-controls --output "$gains" \
    2>&1 | tee "$log_dir/$(basename "$ALARM_ROOT")_r2_probe_$(date +%Y%m%d_%H%M%S).log"
  exit 0
fi
if [[ "$action" == r2-probe-restore ]]; then
  # Diagnostic, one simulator GPU, about a minute: controller state left behind by a state-only restore.
  gpu=${R2_GPU:-0}
  mkdir -p "$r2_dir"
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" PYTHONPATH="$ROBOCASA_REPO" \
    "$py" -u -m robocasa.recovery.expert_recovery probe-restore --output "$r2_dir/restore_probe.json" \
    2>&1 | tee "$log_dir/$(basename "$ALARM_ROOT")_r2_probe_restore_$(date +%Y%m%d_%H%M%S).log"
  exit 0
fi
if [[ "$action" == r2-self-replay-diag ]]; then
  # Diagnostic self-replay, one simulator GPU, background: the executor and the demo's own actions
  # from the same restore, R2_DEMOS demos per stage (default 5), videos of the first R2_RECORD (default 2).
  # R2_STAGES="TASK:predicate ..." limits the stages; R2_DIAG_NAME names the output folder.
  test -f "$gains" || { echo "Missing $gains (run r2-probe first)"; exit 1; }
  gpu=${R2_GPU:-0}
  out="$r2_dir/${R2_DIAG_NAME:-self-replay-diag}"
  resume=()
  [[ ! -e "$out/self_replay.jsonl" ]] || resume=(--resume)
  stages=()
  [[ -z "${R2_STAGES:-}" ]] || stages=(--stages $R2_STAGES)
  mkdir -p "$out"
  git -C "$ROBOCASA_REPO" rev-parse HEAD > "$out/git_commit.txt"
  log="$log_dir/$(basename "$ALARM_ROOT")_r2_$(basename "$out")_$(date +%Y%m%d_%H%M%S).log"
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" PYTHONPATH="$ROBOCASA_REPO" nohup "$py" -u \
    -m robocasa.recovery.expert_recovery self-replay --index-dir "$segments_dir/index" \
    --dataset-base "$ROBOCASA_DATASET_BASE" --gains "$gains" --output-dir "$out" \
    --demos "${R2_DEMOS:-5}" --action-replay --record "${R2_RECORD:-2}" "${stages[@]}" "${resume[@]}" > "$log" 2>&1 &
  echo "self-replay-diag pid=$! gpu=$gpu log=$log out=$out"
  exit 0
fi
if [[ "$action" == r2-self-replay || "$action" == r2-transfer ]]; then
  # One simulator GPU (rendering), no policy server; runs in the background.
  test -f "$gains" || { echo "Missing $gains (run r2-probe first)"; exit 1; }
  gpu=${R2_GPU:-0}
  command=${action#r2-}
  # R2_TAG names a separate output folder (out=<command>_<tag>); R2_ARGS adds arguments (e.g. --record 2).
  out="$r2_dir/$command${R2_TAG:+_$R2_TAG}"
  read -r -a extra <<< "${R2_ARGS:-}"
  resume=()
  [[ ! -e "$out/${command//-/_}.jsonl" ]] || resume=(--resume)
  # Doors the fixture sources open, measured once from their restored demos (shared with Gate R).
  [[ "$command" != transfer ]] || resume+=(--doors "$r2_dir/source_doors.jsonl")
  mkdir -p "$out"
  git -C "$ROBOCASA_REPO" rev-parse HEAD > "$out/git_commit.txt"
  log="$log_dir/$(basename "$ALARM_ROOT")_r2_${command}${R2_TAG:+_$R2_TAG}_$(date +%Y%m%d_%H%M%S).log"
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" PYTHONPATH="$ROBOCASA_REPO" nohup "$py" -u \
    -m robocasa.recovery.expert_recovery "$command" --index-dir "$segments_dir/index" \
    --dataset-base "$ROBOCASA_DATASET_BASE" --gains "$gains" --output-dir "$out" "${resume[@]}" ${extra[@]+"${extra[@]}"} > "$log" 2>&1 &
  echo "$command pid=$! gpu=$gpu log=$log out=$out"
  exit 0
fi
if [[ "$action" == r2-status ]]; then
  echo "self-replay records: $(cat "$r2_dir/self-replay/self_replay.jsonl" 2>/dev/null | wc -l)"
  echo "transfer records: $(cat "$r2_dir/transfer/transfer.jsonl" 2>/dev/null | wc -l)"
  echo "gate-r attempts: $(cat "$r2_dir"/gate_r/shard*/attempts.jsonl 2>/dev/null | wc -l)"
  for shard in "$r2_dir"/gate_r/shard*; do
    test -f "$shard/worker_failure.json" && { echo "WORKER FAILED ($shard):"; cat "$shard/worker_failure.json"; }
  done
  exit 0
fi
if [[ "$action" == r2-analyze ]]; then
  args=()
  [[ ! -e "$r2_dir/self-replay/self_replay.jsonl" ]] || args+=(--self-replay "$r2_dir/self-replay")
  [[ ! -e "$r2_dir/transfer/transfer.jsonl" ]] || args+=(--transfer "$r2_dir/transfer")
  [[ ! -d "$r2_dir/gate_r" ]] || args+=(--gate-r "$r2_dir/gate_r" --audit-dir "$audit_dir")
  exec "$py" -m robocasa.recovery.expert_recovery analyze "${args[@]}"
fi
if [[ "$action" == r2-export ]]; then
  # CPU only: the recorded Gate R attempts (successes by default, R2_EXPORT_INCLUDE=all for every
  # attempt) as one LeRobot folder per task, readable by the XR-1 Step 0 sample builder.
  out=${R2_EXPORT_DIR:-$STORAGE_BS/robocasa_failure_datasets/r2_recoveries_$(date +%Y%m%d_%H%M%S)}
  PYTHONPATH="$ROBOCASA_REPO" "$py" -u -m robocasa.recovery.expert_recovery export-lerobot \
    --gate-r "$r2_dir/gate_r" --output-dir "$out" --include "${R2_EXPORT_INCLUDE:-success}"
  echo "out=$out"
  exit 0
fi
if [[ "$action" == r2-gate ]]; then
  # Gate R: one ladder worker (simulator GPU + XR-1 server GPU + port) per pair, a task shard each.
  test -f "$gains" || { echo "Missing $gains (run r2-probe first)"; exit 1; }
  grep -q '"passed": true' "$r2_dir/self-replay/self_replay_summary.json" 2>/dev/null \
    && grep -q '"passed": true' "$r2_dir/transfer/transfer_summary.json" 2>/dev/null \
    || [[ -n "${R2_SKIP_CHECKS:-}" ]] || { echo "The executor checks have not passed (plan: R2 part 3)"; exit 1; }
  gate_root="$r2_dir/gate_r"
  extra=(--source-runs "${sources[@]}" --alarms "$alarms" --audit-dir "$audit_dir" --index-dir "$segments_dir/index"
         --dataset-base "$ROBOCASA_DATASET_BASE" --gains "$gains" --doors "$r2_dir/source_doors.jsonl")
  [[ ! -d "$gate_root" ]] || extra+=(--resume)
  mkdir -p "$gate_root"
  git -C "$ROBOCASA_REPO" rev-parse HEAD > "$gate_root/git_commit.txt"
  export LADDER_ROOT="$gate_root" LADDER_WORKER_KIND=r2_gate
  # shellcheck disable=SC2206
  pairs=(${R2_GPU_PAIRS:-$LADDER_GPU_PAIRS})
  # The task split is fixed by the number of shards (R2_NUM_SHARDS, default one per pair). R2_SHARDS
  # (e.g. "1") launches only those shards, on the pairs in order, so a shard can be rerun on a
  # smaller allocation without changing which tasks it holds (its registered gate_r_plan.json).
  nshards=${R2_NUM_SHARDS:-${#pairs[@]}}
  # shellcheck disable=SC2206
  shards=(${R2_SHARDS:-$(seq 0 $((nshards - 1)))})
  (( ${#shards[@]} <= ${#pairs[@]} )) || { echo "Shards (${shards[*]}) outnumber GPU pairs (${pairs[*]})"; exit 1; }
  for i in "${!shards[@]}"; do
    shard=${shards[$i]}
    (( shard >= 0 && shard < nshards )) || { echo "Shard $shard is outside 0..$((nshards - 1))"; exit 1; }
    rm -f "$gate_root/shard$shard/worker_failure.json"
    gpu=${pairs[$i]%%:*}; server_gpu=${pairs[$i]##*:}
    [[ "$gpu" != "$server_gpu" ]] || { echo "Use separate simulator and server GPUs ($gpu)"; exit 1; }
    port=$((${R2_PORT_BASE:-10480} + shard))
    export LADDER_WORKER_LOG="$log_dir/$(basename "$ALARM_ROOT")_r2_gate_shard${shard}_$(date +%Y%m%d_%H%M%S).log"
    nohup bash "$ROBOCASA_REPO/scripts/run_recoverability_ladder_xr1.sh" worker \
      "$shard" "$nshards" "$gpu" "$server_gpu" "$port" "${extra[@]}" > "$LADDER_WORKER_LOG" 2>&1 &
    echo "shard=$shard of $nshards pid=$! sim_gpu=$gpu server_gpu=$server_gpu port=$port log=$LADDER_WORKER_LOG"
  done
  exit 0
fi

# start | resume: one ladder worker per GPU pair, writing to $branch_root/shard<i>.
test -f "$alarms" || { echo "Missing $alarms (run score first)"; exit 1; }
extra=(--source-run "${sources[@]}" --alarms "$alarms" --k-branches "$ALARM_K" --offsets "${offsets[@]}"
       --budget-mode "$ALARM_BUDGET_MODE" --budget-fraction "$ALARM_BUDGET_FRACTION")
if [[ "$action" == start ]]; then
  [[ ! -e "$branch_root" ]] || { echo "$branch_root exists; use resume"; exit 1; }
else
  test -d "$branch_root" || { echo "Missing $branch_root"; exit 1; }
  for shard in "$branch_root"/shard*; do rm -f "$shard/worker_failure.json"; done
  extra+=(--resume)
fi
mkdir -p "$branch_root"
git -C "$ROBOCASA_REPO" rev-parse HEAD > "$branch_root/git_commit.txt"
export LADDER_ROOT="$branch_root" LADDER_WORKER_KIND=alarm_branch
# shellcheck disable=SC2206
pairs=($LADDER_GPU_PAIRS)
nshards=${#pairs[@]}
for shard in "${!pairs[@]}"; do
  gpu=${pairs[$shard]%%:*}; server_gpu=${pairs[$shard]##*:}
  [[ "$gpu" != "$server_gpu" ]] || { echo "Use separate simulator and server GPUs ($gpu)"; exit 1; }
  port=$((LADDER_PORT_BASE + shard))
  export LADDER_WORKER_LOG="$log_dir/$(basename "$ALARM_ROOT")_branch_shard${shard}_$(date +%Y%m%d_%H%M%S).log"
  nohup bash "$ROBOCASA_REPO/scripts/run_recoverability_ladder_xr1.sh" worker \
    "$shard" "$nshards" "$gpu" "$server_gpu" "$port" "${extra[@]}" > "$LADDER_WORKER_LOG" 2>&1 &
  echo "shard=$shard pid=$! sim_gpu=$gpu server_gpu=$server_gpu port=$port log=$LADDER_WORKER_LOG"
done
