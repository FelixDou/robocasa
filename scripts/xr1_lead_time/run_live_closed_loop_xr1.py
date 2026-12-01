"""Step 3B / P3 / P1: Live Online Closed-Loop XR-1 + Qwen3-VL Execution & Recovery Benchmark.

Runs genuine closed-loop fixed-budget sessions LIVE in RoboCasa with a frozen XR-1
policy server and live online monitoring:
  - **ZERO privileged simulator state** read by the monitor at runtime.
  - **ZERO white-box XR-1 DiT latents** (``collect_safe_features=False``).
  - **ZERO target-task training or calibration** (148-D grasp MLP & channel-aligned
    conformal thresholds fitted strictly on XR-1 Train-10, deployed zero-shot on
    held-out unseen tasks).
  - **100% automated LLM task graphs** generated live from raw ``task_instruction``
    using local ``Qwen3-VL-4B-Instruct``.

Supports exact-paired comparison across selectable live arms on identical seed streams
under a fixed step budget ``B = budget_mult * horizon`` (default ``2.0H``) and optional
physical reset overhead ``R`` (``--reset-overhead-steps``, e.g. ``60`` steps = ``3.0 s``):
  1. ``unmonitored``: standard frozen XR-1 (no early aborts).
  2. ``global_timer``: Train-10 calibrated conformal global timer ``G``.
  3. ``grasp_stage_only``: 148-D black-box grasp stage clock ONLY (ZERO VLM calls).
  4. ``ours_blackbox_ungated``: 148-D grasp MLP + Auto LLM-graph ``Qwen3-VL-4B``
     Test-1 physical alarm (NO Test-2 deferral gate).
  5. ``ours_blackbox_fixed_grace``: exact same Test-1 detector deferred by a blind
     fixed grace period (``--fixed-grace-steps``, default ``48`` steps = ``2.4 s``).
  6. ``ours_blackbox_gated``: full Test-1 + Test-2 ``vlm_logit_delta`` recovery gate.
  7. ``ours_blackbox_in_place_reprompt`` (P3): full Test-1 + Test-2 monitor that, on
     first alarm with an unverified LLM task-graph predicate, resets XR-1's action
     chunk and re-prompts in-place with the exact unverified imperative subgoal
     (preserving already-completed subtasks) for up to ``--reprompt-max-steps`` before
     falling back to abort-and-retry if still unverified.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
from typing import Any
import zlib

import numpy as np
from PIL import Image

from .extract_vlm_destinations import ANSWER_INSTRUCTION, DEFAULT_QWEN3_VL_DIR, Qwen3VLTernaryScorer
from .generate_llm_task_graphs import generate_task_graph_with_qwen, question_to_subgoal_instruction
from .online_monitor import OnlinePhysicalRecoveryMonitor, fit_deployable_online_bundle


DEFAULT_LIVE_TASKS = ("KettleBoiling", "BreadSelection", "WaffleReheat", "SearingMeat")
ALL_LIVE_ARMS = (
    "unmonitored",
    "global_timer",
    "grasp_stage_only",
    "ours_blackbox_ungated",
    "ours_blackbox_fixed_grace",
    "ours_blackbox_gated",
    "ours_blackbox_in_place_reprompt",
)
DEFAULT_LIVE_ARMS = ("unmonitored", "global_timer", "ours_blackbox_gated")
VLM_LIVE_ARMS = frozenset(
    {
        "ours_blackbox_ungated",
        "ours_blackbox_fixed_grace",
        "ours_blackbox_gated",
        "ours_blackbox_in_place_reprompt",
    }
)
CONTROL_HZ = 20.0
STEPS_PER_HOUR = CONTROL_HZ * 3600.0


def _extract_pil_3cam(obs: dict[str, Any]) -> tuple[Image.Image, Image.Image, Image.Image]:
    left = Image.fromarray(np.ascontiguousarray(obs["video.robot0_agentview_left"], dtype=np.uint8))
    right = Image.fromarray(np.ascontiguousarray(obs["video.robot0_agentview_right"], dtype=np.uint8))
    wrist = Image.fromarray(np.ascontiguousarray(obs["video.robot0_eye_in_hand"], dtype=np.uint8))
    return left, right, wrist


def _percentile_summary(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def _reset_env_safe(env: Any, seed: int) -> dict[str, Any]:
    res = env.reset(seed=int(seed))
    if isinstance(res, tuple) and len(res) == 2:
        return res[0]
    return res


def _get_instruction_safe(env: Any, obs: dict[str, Any]) -> str:
    from robocasa.recovery.recovery_rollout import _env_task_instruction, _observation_instruction

    return str(_observation_instruction(obs) or _env_task_instruction(env) or "")


def _exact_two_sided_sign_p(wins: int, losses: int) -> float:
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def _paired_session_bootstrap(
    records: list[dict[str, Any]],
    arm_a: str,
    arm_b: str,
    *,
    num_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired exact win-loss-tie + task-stratified session bootstrap for ``arm_a - arm_b``."""
    wins = losses = ties = 0
    sr_wins = sr_losses = 0
    for r in records:
        a = r["arms"][arm_a]
        b = r["arms"][arm_b]
        sa, sb = bool(a["session_succeeded"]), bool(b["session_succeeded"])
        ba = int(a.get("total_budget_steps", a["total_env_steps"]))
        bb = int(b.get("total_budget_steps", b["total_env_steps"]))
        if sa and not sb:
            wins += 1
            sr_wins += 1
        elif sb and not sa:
            losses += 1
            sr_losses += 1
        elif sa and sb:
            if ba < bb:
                wins += 1
            elif ba > bb:
                losses += 1
            else:
                ties += 1
        else:
            ties += 1

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r)
    tasks = sorted(by_task)

    def _macro_metrics(sample_by_task: dict[str, list[dict[str, Any]]]) -> tuple[float, float]:
        sr_diffs = []
        tp_pcts = []
        for t in tasks:
            recs = sample_by_task[t]
            n = len(recs)
            sa = sum(1 for x in recs if x["arms"][arm_a]["session_succeeded"])
            sb = sum(1 for x in recs if x["arms"][arm_b]["session_succeeded"])
            ba = sum(int(x["arms"][arm_a].get("total_budget_steps", x["arms"][arm_a]["total_env_steps"])) for x in recs)
            bb = sum(int(x["arms"][arm_b].get("total_budget_steps", x["arms"][arm_b]["total_env_steps"])) for x in recs)
            sr_diffs.append((sa - sb) / n)
            tpa = (STEPS_PER_HOUR * sa / ba) if ba > 0 else 0.0
            tpb = (STEPS_PER_HOUR * sb / bb) if bb > 0 else 0.0
            if tpb > 1e-9:
                tp_pcts.append(100.0 * (tpa - tpb) / tpb)
        return float(np.mean(sr_diffs)) if sr_diffs else 0.0, float(np.mean(tp_pcts)) if tp_pcts else 0.0

    pt_sr, pt_tp = _macro_metrics(by_task)
    rng = np.random.default_rng(seed)
    boot_sr = np.empty(num_boot, dtype=np.float64)
    boot_tp = np.empty(num_boot, dtype=np.float64)
    for bi in range(num_boot):
        samp = {}
        for t in tasks:
            recs = by_task[t]
            idx = rng.integers(0, len(recs), size=len(recs))
            samp[t] = [recs[int(i)] for i in idx]
        boot_sr[bi], boot_tp[bi] = _macro_metrics(samp)

    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sr_wins": sr_wins,
        "sr_losses": sr_losses,
        "sign_test_p": round(_exact_two_sided_sign_p(wins, losses), 4),
        "mcnemar_sr_p": round(_exact_two_sided_sign_p(sr_wins, sr_losses), 4),
        "macro_sr_diff_pp": round(100.0 * pt_sr, 2),
        "macro_sr_diff_ci95_pp": [
            round(100.0 * float(np.percentile(boot_sr, 2.5)), 2),
            round(100.0 * float(np.percentile(boot_sr, 97.5)), 2),
        ],
        "macro_tp_gain_pct": round(pt_tp, 2),
        "macro_tp_gain_ci95_pct": [
            round(float(np.percentile(boot_tp, 2.5)), 2),
            round(float(np.percentile(boot_tp, 97.5)), 2),
        ],
    }


def run_live_session_arm(
    *,
    arm_name: str,
    env: Any,
    policy: Any,
    monitor: OnlinePhysicalRecoveryMonitor | None,
    vlm_scorer: Any,
    target_questions: list[dict[str, str]],
    horizon: int,
    budget_steps: int,
    attempt_seeds: list[int],
    reset_overhead_steps: int = 0,
    reprompt_max_steps: int = 480,
    reprompt_min_steps: int = 96,
) -> dict[str, Any]:
    """Execute one complete live closed-loop fixed-budget session for ``arm_name``."""
    from robocasa.recovery.recovery_rollout import _is_task_success, _step_env, set_observation_instruction

    if arm_name not in ALL_LIVE_ARMS:
        raise ValueError(f"Unknown arm_name={arm_name!r}; expected one of {ALL_LIVE_ARMS}")

    uses_vlm = arm_name in VLM_LIVE_ARMS
    target_by_id = {str(q["id"]): q for q in target_questions}

    rem_budget = int(budget_steps)
    total_env_steps = 0
    total_reset_steps = 0
    total_wall_sec = 0.0
    total_policy_sec = 0.0
    total_env_sec = 0.0
    total_monitor_sec = 0.0
    attempts_log: list[dict[str, Any]] = []
    session_succeeded = False

    xr1_infer_ms_list: list[float] = []
    env_step_ms_list: list[float] = []
    grasp_mlp_ms_list: list[float] = []
    vlm_query_ms_list: list[float] = []
    monitor_logic_ms_list: list[float] = []

    t_sess_start = time.perf_counter()

    for attempt_idx, seed in enumerate(attempt_seeds):
        if rem_budget <= 0:
            break
        max_steps_this = min(int(horizon), rem_budget)
        obs = _reset_env_safe(env, seed=int(seed))
        policy.reset()
        # Deterministic per-attempt flow-matching noise for exact paired comparison
        if hasattr(policy, "sampling_seed_base"):
            policy.sampling_seed_base = int(seed) * 1000
        instruction = _get_instruction_safe(env, obs)
        active_instruction = instruction

        if monitor is not None:
            monitor.start_episode(
                horizon=horizon,
                target_questions=(target_questions if uses_vlm else []),
                answer_instruction=ANSWER_INSTRUCTION,
            )

        succeeded = False
        aborted = False
        abort_reason: str | None = None
        abort_step: int | None = None
        first_ungated_alarm_step: int | None = None
        gate_defer_count = 0
        fixed_grace_defer_count = 0
        steps_run = 0
        global_infer_idx = 0

        # P3 bounded in-place subgoal recovery state (active only for ours_blackbox_in_place_reprompt)
        reprompt_used = False
        reprompt_active = False
        reprompt_target_id: str | None = None
        reprompt_start_step: int | None = None
        reprompt_verified_consec = 0
        reprompt_events: list[dict[str, Any]] = []

        for step_t in range(max_steps_this):
            if monitor is not None:
                monitor.record_pre_action_obs(obs)

            # Decision boundary check (strictly causal before XR-1 inference)
            if monitor is not None and policy.at_inference_boundary:
                pil_views = _extract_pil_3cam(obs) if uses_vlm else None
                dec = monitor.step_decision(
                    env_step=step_t,
                    pil_views=pil_views,
                    vlm_scorer=(vlm_scorer if uses_vlm else None),
                )
                grasp_mlp_ms_list.append(dec.grasp_mlp_ms)
                monitor_logic_ms_list.append(dec.monitor_logic_ms)
                if dec.vlm_queried and dec.vlm_ms > 0:
                    vlm_query_ms_list.append(dec.vlm_ms)
                total_monitor_sec += (dec.grasp_mlp_ms + dec.vlm_ms + dec.monitor_logic_ms) / 1000.0
                if dec.should_abort_ungated and first_ungated_alarm_step is None:
                    first_ungated_alarm_step = step_t
                if dec.gate_deferred:
                    gate_defer_count += 1
                if dec.fixed_grace_deferred:
                    fixed_grace_defer_count += 1

                if arm_name == "global_timer" and dec.should_abort_global:
                    aborted = True
                    abort_reason = "global_timer"
                    abort_step = step_t
                    break
                elif arm_name == "grasp_stage_only" and dec.should_abort_grasp_stage_only:
                    aborted = True
                    abort_reason = "grasp_stage_only"
                    abort_step = step_t
                    break
                elif arm_name == "ours_blackbox_ungated" and dec.should_abort_ungated:
                    aborted = True
                    abort_reason = "ours_blackbox_ungated"
                    abort_step = step_t
                    break
                elif arm_name == "ours_blackbox_fixed_grace" and dec.should_abort_fixed_grace:
                    aborted = True
                    abort_reason = "ours_blackbox_fixed_grace"
                    abort_step = step_t
                    break
                elif arm_name == "ours_blackbox_gated" and dec.should_abort_gated:
                    aborted = True
                    abort_reason = "ours_blackbox_gated"
                    abort_step = step_t
                    break
                elif arm_name == "ours_blackbox_in_place_reprompt":
                    if reprompt_active:
                        assert reprompt_target_id is not None and reprompt_start_step is not None
                        elapsed_rp = step_t - reprompt_start_step
                        if dec.vlm_queried:
                            p_target = float(dec.vlm_probs_ema.get(reprompt_target_id, 0.0))
                            if p_target >= 0.65 and not dec.any_grasp:
                                reprompt_verified_consec += 1
                            else:
                                reprompt_verified_consec = 0

                        if elapsed_rp >= int(reprompt_min_steps) and reprompt_verified_consec >= 2:
                            # Subgoal verified across 2 distinct VLM frames post-release! Restore full instruction.
                            reprompt_active = False
                            active_instruction = instruction
                            policy.reset()
                            if hasattr(policy, "sampling_seed_base"):
                                policy.sampling_seed_base = int(seed) * 1000 + global_infer_idx
                            monitor.notify_in_place_recovery_verified(step_t, reprompt_target_id)
                            reprompt_events[-1]["outcome"] = "target_verified_resumed"
                            reprompt_events[-1]["end_step"] = int(step_t)
                        elif elapsed_rp >= int(reprompt_max_steps):
                            # Bounded in-place attempt expired -> clean fallback to abort-and-retry
                            reprompt_active = False
                            reprompt_events[-1]["outcome"] = "fallback_abort"
                            reprompt_events[-1]["end_step"] = int(step_t)
                            aborted = True
                            abort_reason = "in_place_reprompt_fallback_abort"
                            abort_step = step_t
                            break
                    elif dec.should_abort_gated:
                        if (not reprompt_used) and (dec.alarm_target_id is not None) and (dec.alarm_target_id in target_by_id):
                            reprompt_used = True
                            reprompt_active = True
                            reprompt_target_id = dec.alarm_target_id
                            reprompt_start_step = step_t
                            reprompt_verified_consec = 0
                            subgoal_instr = question_to_subgoal_instruction(
                                target_by_id[reprompt_target_id],
                                task_instruction=instruction,
                            )
                            active_instruction = subgoal_instr
                            policy.reset()
                            if hasattr(policy, "sampling_seed_base"):
                                policy.sampling_seed_base = int(seed) * 1000 + global_infer_idx
                            reprompt_events.append(
                                {
                                    "target_id": reprompt_target_id,
                                    "subgoal_instruction": subgoal_instr,
                                    "trigger_step": int(step_t),
                                    "latched_before": list(dec.latched_targets),
                                    "outcome": "active",
                                    "end_step": None,
                                }
                            )
                        else:
                            aborted = True
                            abort_reason = "ours_blackbox_in_place_reprompt_abort"
                            abort_step = step_t
                            break

            is_infer = bool(policy.at_inference_boundary)
            pol_obs = (
                set_observation_instruction(obs, active_instruction)
                if active_instruction != instruction
                else obs
            )
            t0_p = time.perf_counter()
            action = policy(pol_obs, instruction=active_instruction)
            dt_p = time.perf_counter() - t0_p
            total_policy_sec += dt_p
            if is_infer:
                xr1_infer_ms_list.append(dt_p * 1000.0)
                global_infer_idx += 1

            t0_e = time.perf_counter()
            obs, reward, done, info = _step_env(env, action)
            dt_e = time.perf_counter() - t0_e
            total_env_sec += dt_e
            env_step_ms_list.append(dt_e * 1000.0)

            if monitor is not None:
                monitor.record_executed_action(action)
            steps_run = step_t + 1

            if _is_task_success(info, reward=reward, env=env):
                succeeded = True
                if reprompt_active and reprompt_events:
                    reprompt_events[-1]["outcome"] = "task_succeeded_during_reprompt"
                    reprompt_events[-1]["end_step"] = int(steps_run)
                break
            if done:
                break

        if reprompt_active and reprompt_events and reprompt_events[-1]["outcome"] == "active":
            reprompt_events[-1]["outcome"] = "budget_or_horizon_ended"
            reprompt_events[-1]["end_step"] = int(steps_run)

        total_env_steps += steps_run
        rem_budget -= steps_run
        attempts_log.append(
            {
                "attempt_idx": attempt_idx,
                "seed": int(seed),
                "steps_run": int(steps_run),
                "succeeded": bool(succeeded),
                "aborted": bool(aborted),
                "abort_reason": abort_reason,
                "abort_step": abort_step,
                "first_ungated_alarm_step": first_ungated_alarm_step,
                "saved_by_gate_live": bool(
                    succeeded
                    and first_ungated_alarm_step is not None
                    and not aborted
                    and gate_defer_count > 0
                    and len(reprompt_events) == 0
                ),
                "saved_by_fixed_grace_live": bool(
                    succeeded
                    and first_ungated_alarm_step is not None
                    and not aborted
                    and fixed_grace_defer_count > 0
                    and arm_name == "ours_blackbox_fixed_grace"
                ),
                "gate_defer_count": int(gate_defer_count),
                "fixed_grace_defer_count": int(fixed_grace_defer_count),
                "reprompt_events": reprompt_events,
                "in_place_reprompt_rescued": bool(
                    succeeded and len(reprompt_events) > 0 and not aborted
                ),
            }
        )
        if succeeded:
            session_succeeded = True
            break
        if rem_budget > 0 and reset_overhead_steps > 0 and (attempt_idx + 1) < len(attempt_seeds):
            charged_reset = min(rem_budget, int(reset_overhead_steps))
            rem_budget -= charged_reset
            total_reset_steps += charged_reset

    total_wall_sec = time.perf_counter() - t_sess_start
    total_budget_steps = int(total_env_steps + total_reset_steps)
    return {
        "arm": arm_name,
        "budget_steps": int(budget_steps),
        "reset_overhead_steps": int(reset_overhead_steps),
        "session_succeeded": bool(session_succeeded),
        "num_attempts": len(attempts_log),
        "total_env_steps": int(total_env_steps),
        "total_reset_steps": int(total_reset_steps),
        "total_budget_steps": total_budget_steps,
        "total_wall_sec": round(float(total_wall_sec), 3),
        "total_policy_sec": round(float(total_policy_sec), 3),
        "total_env_sec": round(float(total_env_sec), 3),
        "total_monitor_sec": round(float(total_monitor_sec), 3),
        "num_aborts": sum(1 for a in attempts_log if a["aborted"]),
        "total_gate_defers": sum(int(a["gate_defer_count"]) for a in attempts_log),
        "total_fixed_grace_defers": sum(int(a["fixed_grace_defer_count"]) for a in attempts_log),
        "live_saved_by_gate": sum(1 for a in attempts_log if a["saved_by_gate_live"]),
        "num_reprompts": sum(len(a["reprompt_events"]) for a in attempts_log),
        "in_place_reprompt_rescues": sum(1 for a in attempts_log if a["in_place_reprompt_rescued"]),
        "attempts": attempts_log,
        "timings": {
            "xr1_infer": _percentile_summary(xr1_infer_ms_list),
            "env_step": _percentile_summary(env_step_ms_list),
            "grasp_mlp": _percentile_summary(grasp_mlp_ms_list),
            "vlm_query": _percentile_summary(vlm_query_ms_list),
            "monitor_logic": _percentile_summary(monitor_logic_ms_list),
        },
        "_raw_timings_ms": {
            "xr1_infer": [round(x, 3) for x in xr1_infer_ms_list],
            "grasp_mlp": [round(x, 4) for x in grasp_mlp_ms_list],
            "vlm_query": [round(x, 3) for x in vlm_query_ms_list],
            "monitor_logic": [round(x, 4) for x in monitor_logic_ms_list],
        },
    }


def run_live_worker(args: argparse.Namespace) -> None:
    from robocasa.recovery.safe.collect_atomic_rollouts import _runtime
    from robocasa.recovery.safe.atomic_tasks import registered_safe_task_horizons

    out_dir = Path(args.output_dir)
    sess_dir = out_dir / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = Path(args.bundle_dir)

    arms = tuple(args.arms)
    for arm in arms:
        if arm not in ALL_LIVE_ARMS:
            raise ValueError(f"Unsupported arm {arm!r}; valid arms: {ALL_LIVE_ARMS}")
    needs_vlm = any(arm in VLM_LIVE_ARMS for arm in arms)

    runtime = _runtime()
    safe_horizons = registered_safe_task_horizons()
    policy_factory = runtime["load_factory"]("robocasa.recovery.xiaomi_robotics_1_policy:make_policy")
    vlm_scorer = Qwen3VLTernaryScorer(Path(args.qwen_model_dir)) if needs_vlm else None
    monitor = OnlinePhysicalRecoveryMonitor.from_bundle_dir(
        bundle_dir,
        replan_steps=16,
        vlm_stride=int(args.vlm_stride),
        gate_lookback_decisions=4,
        gate_delta=float(args.gate_delta),
        max_defer_steps=int(args.max_defer_steps),
        fixed_grace_steps=int(args.fixed_grace_steps),
    )

    graphs_cache_path = out_dir / f"live_llm_graphs_port{args.port}.json"
    graphs_cache: dict[str, Any] = {}
    if graphs_cache_path.exists():
        graphs_cache = json.loads(graphs_cache_path.read_text())

    sess_start = int(args.session_start)
    sess_end = int(args.session_end) if args.session_end is not None else int(args.num_sessions)

    for task_name in args.tasks:
        horizon = int(safe_horizons[task_name])
        budget_steps = int(round(float(args.budget_mult) * horizon))
        pending_sessions = [
            s_idx
            for s_idx in range(sess_start, sess_end)
            if not (sess_dir / f"{task_name}__s{s_idx:02d}.json").exists()
        ]
        if not pending_sessions:
            print(f"[Live] {task_name}: sessions [{sess_start},{sess_end}) already completed, skipping.", flush=True)
            continue

        env = runtime["make_env"](task_name, "gym", "pretrain", int(args.seed_base), True)
        policy = None
        try:
            policy_args = {
                "host": args.host,
                "port": int(args.port),
                "replan_steps": 16,
                "collect_safe_features": False,
                "policy_name": "Xiaomi-Robotics-1-RoboCasa365",
                "policy_checkpoint": str(args.xr1_model_dir),
                "crop_ratio": 0.95,
                "observation_history": 4,
                "observation_interval": 2,
            }
            policy = runtime["call_factory"](policy_factory, env, policy_args)

            # Generate 100% automated LLM task graph ONCE from raw task_instruction
            probe_obs = _reset_env_safe(env, seed=int(args.seed_base))
            raw_instr = _get_instruction_safe(env, probe_obs)
            if not needs_vlm:
                target_questions = []
                llm_graph_gen_ms = 0.0
            elif task_name in graphs_cache:
                target_questions = graphs_cache[task_name]["questions"]
                llm_graph_gen_ms = float(graphs_cache[task_name]["gen_ms"])
            else:
                t0_llm = time.perf_counter()
                target_questions, raw_resp = generate_task_graph_with_qwen(vlm_scorer, raw_instr)
                llm_graph_gen_ms = (time.perf_counter() - t0_llm) * 1000.0
                graphs_cache[task_name] = {
                    "task_instruction": raw_instr,
                    "questions": target_questions,
                    "raw_response": raw_resp,
                    "gen_ms": round(llm_graph_gen_ms, 2),
                }
                graphs_cache_path.write_text(json.dumps(graphs_cache, indent=2) + "\n")
                print(
                    f"[LLM graph] {task_name} ({llm_graph_gen_ms:.0f} ms) -> "
                    f"{len(target_questions)} q: {[(q['id'], q.get('subgoal', '')) for q in target_questions]}",
                    flush=True,
                )

            for s_idx in pending_sessions:
                # Deterministic fresh unseen seed stream shared across all arms in this session
                base_s = int(args.seed_base) + (zlib.crc32(task_name.encode()) % 100000) * 10 + s_idx * 100
                attempt_seeds = [base_s + k for k in range(10)]
                arm_results = {}
                for arm in arms:
                    arm_results[arm] = run_live_session_arm(
                        arm_name=arm,
                        env=env,
                        policy=policy,
                        monitor=(None if arm == "unmonitored" else monitor),
                        vlm_scorer=vlm_scorer,
                        target_questions=target_questions,
                        horizon=horizon,
                        budget_steps=budget_steps,
                        attempt_seeds=attempt_seeds,
                        reset_overhead_steps=int(args.reset_overhead_steps),
                        reprompt_max_steps=int(args.reprompt_max_steps),
                    )
                rec = {
                    "task": task_name,
                    "session_idx": int(s_idx),
                    "horizon": horizon,
                    "budget_steps": budget_steps,
                    "budget_mult": float(args.budget_mult),
                    "reset_overhead_steps": int(args.reset_overhead_steps),
                    "task_instruction": raw_instr,
                    "llm_task_graph": target_questions,
                    "llm_graph_gen_ms": round(llm_graph_gen_ms, 2),
                    "arms": arm_results,
                }
                out_file = sess_dir / f"{task_name}__s{s_idx:02d}.json"
                tmp_file = out_file.with_suffix(".tmp.json")
                tmp_file.write_text(json.dumps(rec, indent=2) + "\n")
                tmp_file.replace(out_file)

                parts = []
                for arm in arms:
                    ar = arm_results[arm]
                    short = {
                        "unmonitored": "U",
                        "global_timer": "G",
                        "grasp_stage_only": "GS",
                        "ours_blackbox_ungated": "Ung",
                        "ours_blackbox_fixed_grace": "FixG",
                        "ours_blackbox_gated": "Gated",
                        "ours_blackbox_in_place_reprompt": "InPl",
                    }.get(arm, arm)
                    extra = f",ab={ar['num_aborts']}" if arm != "unmonitored" else ""
                    if ar["num_reprompts"] > 0:
                        extra += f",rp={ar['num_reprompts']}"
                    parts.append(
                        f"{short}={'S' if ar['session_succeeded'] else 'F'}"
                        f"({ar['total_budget_steps']}st,{ar['num_attempts']}att{extra})"
                    )
                print(f"[Live {task_name} s{s_idx:02d}] " + " | ".join(parts), flush=True)
        finally:
            if policy is not None and hasattr(policy, "close"):
                try:
                    policy.close()
                except Exception:
                    pass
            env.close()


def summarize_live_run(output_dir: Path) -> dict[str, Any]:
    sess_dir = output_dir / "sessions"
    files = sorted(sess_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No session files under {sess_dir}")
    records = [json.loads(f.read_text()) for f in files]

    # Discover common arms cleanly in canonical order
    present = set(records[0]["arms"].keys())
    for r in records[1:]:
        present &= set(r["arms"].keys())
    arms = [a for a in ALL_LIVE_ARMS if a in present] + sorted(present - set(ALL_LIVE_ARMS))
    tasks = sorted({r["task"] for r in records})

    by_arm_summary: dict[str, Any] = {}
    all_lat: dict[str, list[float]] = defaultdict(list)
    llm_gen_ms: dict[str, float] = {}
    lat_arm = next((a for a in ("ours_blackbox_gated", "ours_blackbox_in_place_reprompt", "ours_blackbox_ungated") if a in arms), arms[-1])
    for r in records:
        llm_gen_ms[r["task"]] = float(r.get("llm_graph_gen_ms", 0.0))
        raw_t = r["arms"][lat_arm].get("_raw_timings_ms", {})
        for k in ("xr1_infer", "grasp_mlp", "vlm_query", "monitor_logic"):
            all_lat[k].extend(raw_t.get(k, []))

    has_unmon = "unmonitored" in arms
    for arm in arms:
        per_task = {}
        tot_s = tot_n = tot_env_steps = tot_bsteps = tot_att = tot_ab = tot_def = tot_saved = 0
        tot_rp = tot_rp_resc = tot_rp_ver = tot_rp_fb = tot_rp_prior = 0
        tot_fa_on_unmon_succ = tot_unmon_succ = 0
        tot_wall = tot_mon = 0.0
        for t in tasks:
            trecs = [r for r in records if r["task"] == t]
            arecs = [r["arms"][arm] for r in trecs]
            ns = sum(1 for x in arecs if x["session_succeeded"])
            nn = len(arecs)
            env_st = sum(int(x["total_env_steps"]) for x in arecs)
            bud_st = sum(int(x.get("total_budget_steps", x["total_env_steps"])) for x in arecs)
            wl = sum(float(x["total_wall_sec"]) for x in arecs)
            mn = sum(float(x["total_monitor_sec"]) for x in arecs)
            tp_hr = (STEPS_PER_HOUR * ns / bud_st) if bud_st > 0 else 0.0

            # Count false aborts on attempts where unmonitored succeeded
            fa_t = 0
            us_t = 0
            if has_unmon:
                for r in trecs:
                    u_att0 = r["arms"]["unmonitored"]["attempts"][0] if r["arms"]["unmonitored"]["attempts"] else None
                    a_att0 = r["arms"][arm]["attempts"][0] if r["arms"][arm]["attempts"] else None
                    if u_att0 and u_att0["succeeded"]:
                        us_t += 1
                        if a_att0 and a_att0["aborted"]:
                            fa_t += 1
                    # Also check session-level unmonitored successes aborted on any matching attempt
            rp_events = [ev for x in arecs for att in x["attempts"] for ev in att.get("reprompt_events", [])]
            rp_t = len(rp_events)
            rp_ver_t = sum(1 for ev in rp_events if ev.get("outcome") in ("target_verified_resumed", "task_succeeded_during_reprompt"))
            rp_fb_t = sum(1 for ev in rp_events if ev.get("outcome") == "fallback_abort")
            rp_prior_t = sum(1 for ev in rp_events if len(ev.get("latched_before") or []) > 0)
            rp_resc_t = sum(int(x.get("in_place_reprompt_rescues", 0)) for x in arecs)
            saved_t = sum(int(x.get("live_saved_by_gate", 0)) for x in arecs)

            per_task[t] = {
                "sessions": nn,
                "session_successes": ns,
                "session_sr": round(ns / nn, 4) if nn else 0.0,
                "total_env_steps": env_st,
                "total_budget_steps": bud_st,
                "steps_per_success": round(bud_st / ns, 1) if ns else None,
                "throughput_per_hour": round(tp_hr, 2),
                "total_wall_sec": round(wl, 2),
                "total_monitor_sec": round(mn, 2),
                "num_attempts": sum(int(x["num_attempts"]) for x in arecs),
                "num_aborts": sum(int(x["num_aborts"]) for x in arecs),
                "total_gate_defers": sum(int(x["total_gate_defers"]) for x in arecs),
                "live_saved_by_gate": saved_t,
                "att0_false_aborts_on_unmon_succ": fa_t,
                "att0_unmon_succ": us_t,
                "num_reprompts": rp_t,
                "reprompt_verified_or_succ": rp_ver_t,
                "reprompt_fallback_aborts": rp_fb_t,
                "reprompt_with_prior_latched": rp_prior_t,
                "in_place_reprompt_rescues": rp_resc_t,
            }
            tot_s += ns
            tot_n += nn
            tot_env_steps += env_st
            tot_bsteps += bud_st
            tot_wall += wl
            tot_mon += mn
            tot_att += per_task[t]["num_attempts"]
            tot_ab += per_task[t]["num_aborts"]
            tot_def += per_task[t]["total_gate_defers"]
            tot_saved += saved_t
            tot_fa_on_unmon_succ += fa_t
            tot_unmon_succ += us_t
            tot_rp += rp_t
            tot_rp_ver += rp_ver_t
            tot_rp_fb += rp_fb_t
            tot_rp_prior += rp_prior_t
            tot_rp_resc += rp_resc_t

        macro_sr = float(np.mean([per_task[t]["session_sr"] for t in tasks]))
        macro_tp = float(np.mean([per_task[t]["throughput_per_hour"] for t in tasks]))
        pooled_tp = (STEPS_PER_HOUR * tot_s / tot_bsteps) if tot_bsteps > 0 else 0.0
        by_arm_summary[arm] = {
            "sessions": tot_n,
            "session_successes": tot_s,
            "pooled_session_sr": round(tot_s / tot_n, 4) if tot_n else 0.0,
            "macro_session_sr": round(macro_sr, 4),
            "total_env_steps": tot_env_steps,
            "total_budget_steps": tot_bsteps,
            "pooled_steps_per_success": round(tot_bsteps / tot_s, 1) if tot_s else None,
            "pooled_throughput_per_hour": round(pooled_tp, 2),
            "macro_throughput_per_hour": round(macro_tp, 2),
            "total_wall_sec": round(tot_wall, 2),
            "total_monitor_sec": round(tot_mon, 2),
            "monitor_wall_overhead_pct": round(100.0 * tot_mon / max(1e-6, tot_wall), 2),
            "total_attempts": tot_att,
            "total_aborts": tot_ab,
            "total_gate_defers": tot_def,
            "live_saved_by_gate": tot_saved,
            "att0_false_aborts_on_unmon_succ": tot_fa_on_unmon_succ,
            "att0_unmon_succ": tot_unmon_succ,
            "num_reprompts": tot_rp,
            "reprompt_verified_or_succ": tot_rp_ver,
            "reprompt_fallback_aborts": tot_rp_fb,
            "reprompt_with_prior_latched": tot_rp_prior,
            "in_place_reprompt_rescues": tot_rp_resc,
            "by_task": per_task,
        }

    # Exact paired contrasts
    paired_contrasts: dict[str, Any] = {}
    for ref in ("unmonitored", "global_timer", "ours_blackbox_ungated", "ours_blackbox_fixed_grace", "ours_blackbox_gated"):
        if ref not in arms:
            continue
        for arm in arms:
            if arm == ref:
                continue
            if ref == "unmonitored" or ref == "global_timer" or (
                arm in ("ours_blackbox_gated", "ours_blackbox_in_place_reprompt")
            ):
                paired_contrasts[f"{arm}__vs__{ref}"] = _paired_session_bootstrap(records, arm, ref)

    latency_summary: dict[str, Any] = {k: _percentile_summary(v) for k, v in all_lat.items()}
    latency_summary["llm_graph_gen_once_ms_by_task"] = llm_gen_ms
    if latency_summary.get("vlm_query") and latency_summary.get("grasp_mlp") and latency_summary.get("monitor_logic"):
        amort_ms = (
            latency_summary["grasp_mlp"]["mean_ms"]
            + latency_summary["monitor_logic"]["mean_ms"]
            + 0.5 * latency_summary["vlm_query"]["mean_ms"]
        )
        latency_summary["amortized_monitor_ms_per_800ms_chunk"] = round(amort_ms, 3)
        latency_summary["realtime_budget_fraction_pct"] = round(100.0 * amort_ms / 800.0, 2)

    summary = {
        "schema_version": 2,
        "num_sessions_total": len(records),
        "reset_overhead_steps": int(records[0].get("reset_overhead_steps", 0)),
        "tasks": tasks,
        "arms": by_arm_summary,
        "paired_contrasts": paired_contrasts,
        "realtime_latency": latency_summary,
    }
    (output_dir / "live_closed_loop_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"\n=== LIVE ONLINE CLOSED-LOOP XR-1 SUMMARY ({len(records)} paired sessions, "
        f"R={summary['reset_overhead_steps']} reset steps) ==="
    )
    for arm in arms:
        a = by_arm_summary[arm]
        sps = f"{a['pooled_steps_per_success']:6.1f}" if a["pooled_steps_per_success"] is not None else "   n/a"
        extra = ""
        if a["live_saved_by_gate"] > 0:
            extra += f" gate_save={a['live_saved_by_gate']}"
        if a["num_reprompts"] > 0:
            extra += f" rp={a['num_reprompts']}(ver={a['reprompt_verified_or_succ']},resc={a['in_place_reprompt_rescues']},fb={a['reprompt_fallback_aborts']})"
        print(
            f"  {arm:32s} | SR={100*a['macro_session_sr']:5.1f}% ({a['session_successes']:2d}/{a['sessions']:2d}) "
            f"| tp={a['macro_throughput_per_hour']:5.2f}/hr (pooled={a['pooled_throughput_per_hour']:5.2f}/hr, {sps} st/S) "
            f"| ab={a['total_aborts']:2d} def={a['total_gate_defers']:3d} att0FA={a['att0_false_aborts_on_unmon_succ']}/{a['att0_unmon_succ']}"
            f" | wall={a['total_wall_sec']:6.1f}s{extra}"
        )

    if paired_contrasts:
        print("\n--- Paired Contrasts (W-L-T, Sign-Test p, Macro SR & Throughput 95% CI) ---")
        for key, pc in paired_contrasts.items():
            if key.endswith("__vs__unmonitored") or key.endswith("__vs__global_timer") or key.startswith("ours_blackbox_gated__vs__") or key.startswith("ours_blackbox_in_place_reprompt__vs__"):
                print(
                    f"  {key:55s} | W-L-T={pc['wins']:2d}-{pc['losses']:2d}-{pc['ties']:2d} (p={pc['sign_test_p']:.4f}) "
                    f"| dSR={pc['macro_sr_diff_pp']:+5.1f}pp {pc['macro_sr_diff_ci95_pp']} "
                    f"| dTP={pc['macro_tp_gain_pct']:+5.1f}% {pc['macro_tp_gain_ci95_pct']}"
                )

    print("\n--- Per-Task Live Session Success Rate & Throughput ---")
    for t in tasks:
        row = [
            f"{arm}={by_arm_summary[arm]['by_task'][t]['session_successes']}/{by_arm_summary[arm]['by_task'][t]['sessions']}"
            f"({by_arm_summary[arm]['by_task'][t]['throughput_per_hour']:.1f}/hr)"
            for arm in arms
        ]
        print(f"  {t:20s} | " + " | ".join(row))

    print("\n--- Live Real-Time Inference Latency (H100) ---")
    for k in ("xr1_infer", "grasp_mlp", "vlm_query", "monitor_logic"):
        s = latency_summary.get(k)
        if s:
            print(f"  {k:16s} n={s['n']:5d}  mean={s['mean_ms']:7.3f} ms  p50={s['p50_ms']:7.3f} ms  p95={s['p95_ms']:7.3f} ms")
    if "amortized_monitor_ms_per_800ms_chunk" in latency_summary:
        print(
            f"  Amortized monitor overhead per 16-step (800 ms) chunk: "
            f"{latency_summary['amortized_monitor_ms_per_800ms_chunk']:.2f} ms "
            f"({latency_summary['realtime_budget_fraction_pct']:.2f}% of real-time robot cycle)"
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fit-bundle", "run-live", "summarize"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    # fit-bundle args
    parser.add_argument("--xr1-features", type=Path, default=None)
    parser.add_argument("--xr1-vlm-zs", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--stage-mode", type=str, default="grasp_and_vlm")
    # run-live args
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_LIVE_TASKS))
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_LIVE_ARMS))
    parser.add_argument("--num-sessions", type=int, default=8)
    parser.add_argument("--session-start", type=int, default=0)
    parser.add_argument("--session-end", type=int, default=None)
    parser.add_argument("--budget-mult", type=float, default=2.0)
    parser.add_argument("--reset-overhead-steps", type=int, default=0)
    parser.add_argument("--seed-base", type=int, default=3900007)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10086)
    parser.add_argument("--vlm-stride", type=int, default=2)
    parser.add_argument("--gate-delta", type=float, default=0.5)
    parser.add_argument("--max-defer-steps", type=int, default=96)
    parser.add_argument("--fixed-grace-steps", type=int, default=48)
    parser.add_argument("--reprompt-max-steps", type=int, default=480)
    parser.add_argument("--qwen-model-dir", type=Path, default=Path(DEFAULT_QWEN3_VL_DIR))
    parser.add_argument(
        "--xr1-model-dir",
        type=Path,
        default=Path("/gs/bs/tga-shinoda/felid/robocasa_checkpoints/xiaomi_robotics_1/Xiaomi-Robotics-1-RoboCasa365-safe"),
    )
    args = parser.parse_args(argv)

    if args.mode == "fit-bundle":
        if args.xr1_features is None or args.xr1_vlm_zs is None:
            raise ValueError("--xr1-features and --xr1-vlm-zs are required for fit-bundle")
        fit_deployable_online_bundle(
            xr1_features_dir=args.xr1_features,
            xr1_vlm_zs_dir=args.xr1_vlm_zs,
            output_dir=args.output_dir,
            alpha=args.alpha,
            stage_mode=args.stage_mode,
        )
    elif args.mode == "run-live":
        if args.bundle_dir is None:
            raise ValueError("--bundle-dir is required for run-live")
        run_live_worker(args)
    else:
        summarize_live_run(args.output_dir)


if __name__ == "__main__":
    main()
