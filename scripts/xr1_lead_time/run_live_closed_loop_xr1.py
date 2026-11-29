"""Step 3B: Live Online Closed-Loop XR-1 + Qwen3-VL Execution & Latency Benchmark.

Runs genuine closed-loop fixed-budget abort-and-retry sessions LIVE in RoboCasa
with a frozen XR-1 policy server and live online monitoring:
  - **ZERO privileged simulator state** read by the monitor at runtime.
  - **ZERO white-box XR-1 DiT latents** (``collect_safe_features=False``).
  - **ZERO target-task training or calibration** (148-D grasp MLP & channel-aligned
    conformal thresholds fitted strictly on XR-1 Train-10, deployed zero-shot on
    held-out unseen tasks).
  - **100% automated LLM task graphs** generated live from raw ``task_instruction``
    using local ``Qwen3-VL-4B-Instruct``.

Compares three live arms head-to-head on identical session seed streams under a
fixed environment-step budget ``B = budget_mult * horizon`` (default ``2.0H``):
  1. ``unmonitored``: standard frozen XR-1 (no early aborts).
  2. ``global_timer``: XR-1 + Train-10 calibrated conformal global timer.
  3. ``ours_blackbox_gated``: XR-1 + live 148-D black-box grasp MLP (~0.05 ms) +
     live automated LLM-graph ``Qwen3-VL-4B`` verifier + Test-1 channel-aligned
     physical alarm + Test-2 ``vlm_logit_delta`` recovery gate.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any
import zlib

import numpy as np
from PIL import Image

from .extract_vlm_destinations import ANSWER_INSTRUCTION, DEFAULT_QWEN3_VL_DIR, Qwen3VLTernaryScorer
from .generate_llm_task_graphs import generate_task_graph_with_qwen
from .online_monitor import OnlinePhysicalRecoveryMonitor, fit_deployable_online_bundle


DEFAULT_LIVE_TASKS = ("KettleBoiling", "BreadSelection", "WaffleReheat", "SearingMeat")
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
) -> dict[str, Any]:
    """Execute one complete live closed-loop fixed-budget session for ``arm_name``."""
    from robocasa.recovery.recovery_rollout import _is_task_success, _step_env

    rem_budget = int(budget_steps)
    total_env_steps = 0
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
        # Deterministic per-attempt flow-matching noise for exact paired A/B/C comparison
        if hasattr(policy, "sampling_seed_base"):
            policy.sampling_seed_base = int(seed) * 1000
        instruction = _get_instruction_safe(env, obs)

        if monitor is not None:
            monitor.start_episode(
                horizon=horizon,
                target_questions=target_questions,
                answer_instruction=ANSWER_INSTRUCTION,
            )

        succeeded = False
        aborted = False
        abort_reason: str | None = None
        abort_step: int | None = None
        first_ungated_alarm_step: int | None = None
        gate_defer_count = 0
        steps_run = 0

        for step_t in range(max_steps_this):
            if monitor is not None:
                monitor.record_pre_action_obs(obs)

            # Decision boundary check (strictly causal before XR-1 inference)
            if monitor is not None and policy.at_inference_boundary:
                pil_views = _extract_pil_3cam(obs) if arm_name == "ours_blackbox_gated" else None
                dec = monitor.step_decision(
                    env_step=step_t,
                    pil_views=pil_views,
                    vlm_scorer=(vlm_scorer if arm_name == "ours_blackbox_gated" else None),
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

                if arm_name == "global_timer" and dec.should_abort_global:
                    aborted = True
                    abort_reason = "global_timer"
                    abort_step = step_t
                    break
                if arm_name == "ours_blackbox_gated" and dec.should_abort_gated:
                    aborted = True
                    abort_reason = "ours_blackbox_gated"
                    abort_step = step_t
                    break

            is_infer = bool(policy.at_inference_boundary)
            t0_p = time.perf_counter()
            action = policy(obs, instruction=instruction)
            dt_p = time.perf_counter() - t0_p
            total_policy_sec += dt_p
            if is_infer:
                xr1_infer_ms_list.append(dt_p * 1000.0)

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
                break
            if done:
                break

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
                    succeeded and first_ungated_alarm_step is not None and not aborted
                ),
                "gate_defer_count": int(gate_defer_count),
            }
        )
        if succeeded:
            session_succeeded = True
            break
        if rem_budget > 0 and reset_overhead_steps > 0:
            rem_budget = max(0, rem_budget - int(reset_overhead_steps))

    total_wall_sec = time.perf_counter() - t_sess_start
    return {
        "arm": arm_name,
        "budget_steps": int(budget_steps),
        "session_succeeded": bool(session_succeeded),
        "num_attempts": len(attempts_log),
        "total_env_steps": int(total_env_steps),
        "total_wall_sec": round(float(total_wall_sec), 3),
        "total_policy_sec": round(float(total_policy_sec), 3),
        "total_env_sec": round(float(total_env_sec), 3),
        "total_monitor_sec": round(float(total_monitor_sec), 3),
        "num_aborts": sum(1 for a in attempts_log if a["aborted"]),
        "total_gate_defers": sum(int(a["gate_defer_count"]) for a in attempts_log),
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

    runtime = _runtime()
    safe_horizons = registered_safe_task_horizons()
    policy_factory = runtime["load_factory"]("robocasa.recovery.xiaomi_robotics_1_policy:make_policy")
    vlm_scorer = Qwen3VLTernaryScorer(Path(args.qwen_model_dir))
    monitor = OnlinePhysicalRecoveryMonitor.from_bundle_dir(
        bundle_dir,
        replan_steps=16,
        vlm_stride=int(args.vlm_stride),
        gate_lookback_decisions=4,
        gate_delta=float(args.gate_delta),
        max_defer_steps=int(args.max_defer_steps),
    )

    graphs_cache_path = out_dir / f"live_llm_graphs_port{args.port}.json"
    graphs_cache: dict[str, Any] = {}
    if graphs_cache_path.exists():
        graphs_cache = json.loads(graphs_cache_path.read_text())

    arms = ("unmonitored", "global_timer", "ours_blackbox_gated")
    for task_idx, task_name in enumerate(args.tasks):
        horizon = int(safe_horizons[task_name])
        budget_steps = int(round(float(args.budget_mult) * horizon))
        pending_sessions = [
            s_idx
            for s_idx in range(int(args.num_sessions))
            if not (sess_dir / f"{task_name}__s{s_idx:02d}.json").exists()
        ]
        if not pending_sessions:
            print(f"[Live] {task_name}: all {args.num_sessions} sessions already completed, skipping.", flush=True)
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
            if task_name in graphs_cache:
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
                    f"{len(target_questions)} q: {[q['id'] for q in target_questions]}",
                    flush=True,
                )

            for s_idx in pending_sessions:
                # Deterministic fresh unseen seed stream shared across all 3 arms in this session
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
                    )
                rec = {
                    "task": task_name,
                    "session_idx": int(s_idx),
                    "horizon": horizon,
                    "budget_steps": budget_steps,
                    "budget_mult": float(args.budget_mult),
                    "task_instruction": raw_instr,
                    "llm_task_graph": target_questions,
                    "llm_graph_gen_ms": round(llm_graph_gen_ms, 2),
                    "arms": arm_results,
                }
                out_file = sess_dir / f"{task_name}__s{s_idx:02d}.json"
                tmp_file = out_file.with_suffix(".tmp.json")
                tmp_file.write_text(json.dumps(rec, indent=2) + "\n")
                tmp_file.replace(out_file)

                u = arm_results["unmonitored"]
                g = arm_results["global_timer"]
                o = arm_results["ours_blackbox_gated"]
                print(
                    f"[Live {task_name} s{s_idx:02d}] "
                    f"Unmon={'S' if u['session_succeeded'] else 'F'}({u['total_env_steps']}st,{u['num_attempts']}att) | "
                    f"G={'S' if g['session_succeeded'] else 'F'}({g['total_env_steps']}st,{g['num_attempts']}att) | "
                    f"Ours={'S' if o['session_succeeded'] else 'F'}({o['total_env_steps']}st,{o['num_attempts']}att,"
                    f"ab={o['num_aborts']},def={o['total_gate_defers']})",
                    flush=True,
                )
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
    arms = ("unmonitored", "global_timer", "ours_blackbox_gated")
    tasks = sorted({r["task"] for r in records})

    by_arm_summary: dict[str, Any] = {}
    all_lat: dict[str, list[float]] = defaultdict(list)
    llm_gen_ms: dict[str, float] = {}
    for r in records:
        llm_gen_ms[r["task"]] = float(r.get("llm_graph_gen_ms", 0.0))
        raw_t = r["arms"]["ours_blackbox_gated"].get("_raw_timings_ms", {})
        for k in ("xr1_infer", "grasp_mlp", "vlm_query", "monitor_logic"):
            all_lat[k].extend(raw_t.get(k, []))

    for arm in arms:
        per_task = {}
        tot_s = tot_n = tot_steps = tot_att = tot_ab = tot_def = 0
        tot_wall = tot_mon = 0.0
        for t in tasks:
            trecs = [r["arms"][arm] for r in records if r["task"] == t]
            ns = sum(1 for x in trecs if x["session_succeeded"])
            nn = len(trecs)
            st = sum(int(x["total_env_steps"]) for x in trecs)
            wl = sum(float(x["total_wall_sec"]) for x in trecs)
            mn = sum(float(x["total_monitor_sec"]) for x in trecs)
            tp_hr = (STEPS_PER_HOUR * ns / st) if st > 0 else 0.0
            per_task[t] = {
                "sessions": nn,
                "session_successes": ns,
                "session_sr": round(ns / nn, 4) if nn else 0.0,
                "total_env_steps": st,
                "steps_per_success": round(st / ns, 1) if ns else None,
                "throughput_per_hour": round(tp_hr, 2),
                "total_wall_sec": round(wl, 2),
                "total_monitor_sec": round(mn, 2),
                "num_attempts": sum(int(x["num_attempts"]) for x in trecs),
                "num_aborts": sum(int(x["num_aborts"]) for x in trecs),
                "total_gate_defers": sum(int(x["total_gate_defers"]) for x in trecs),
            }
            tot_s += ns
            tot_n += nn
            tot_steps += st
            tot_wall += wl
            tot_mon += mn
            tot_att += per_task[t]["num_attempts"]
            tot_ab += per_task[t]["num_aborts"]
            tot_def += per_task[t]["total_gate_defers"]

        macro_sr = float(np.mean([per_task[t]["session_sr"] for t in tasks]))
        macro_tp = float(np.mean([per_task[t]["throughput_per_hour"] for t in tasks]))
        pooled_tp = (STEPS_PER_HOUR * tot_s / tot_steps) if tot_steps > 0 else 0.0
        by_arm_summary[arm] = {
            "sessions": tot_n,
            "session_successes": tot_s,
            "pooled_session_sr": round(tot_s / tot_n, 4) if tot_n else 0.0,
            "macro_session_sr": round(macro_sr, 4),
            "total_env_steps": tot_steps,
            "pooled_steps_per_success": round(tot_steps / tot_s, 1) if tot_s else None,
            "pooled_throughput_per_hour": round(pooled_tp, 2),
            "macro_throughput_per_hour": round(macro_tp, 2),
            "total_wall_sec": round(tot_wall, 2),
            "total_monitor_sec": round(tot_mon, 2),
            "monitor_wall_overhead_pct": round(100.0 * tot_mon / max(1e-6, tot_wall), 2),
            "total_attempts": tot_att,
            "total_aborts": tot_ab,
            "total_gate_defers": tot_def,
            "by_task": per_task,
        }

    latency_summary = {
        k: _percentile_summary(v) for k, v in all_lat.items()
    }
    latency_summary["llm_graph_gen_once_ms_by_task"] = llm_gen_ms
    # Real-time budget fraction per 16-step (800 ms) control chunk at vlm_stride=2
    if latency_summary.get("vlm_query") and latency_summary.get("grasp_mlp") and latency_summary.get("monitor_logic"):
        amort_ms = (
            latency_summary["grasp_mlp"]["mean_ms"]
            + latency_summary["monitor_logic"]["mean_ms"]
            + 0.5 * latency_summary["vlm_query"]["mean_ms"]
        )
        latency_summary["amortized_monitor_ms_per_800ms_chunk"] = round(amort_ms, 3)
        latency_summary["realtime_budget_fraction_pct"] = round(100.0 * amort_ms / 800.0, 2)

    summary = {
        "schema_version": 1,
        "num_sessions_total": len(records),
        "tasks": tasks,
        "arms": by_arm_summary,
        "realtime_latency": latency_summary,
    }
    (output_dir / "live_closed_loop_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== STEP 3B: LIVE ONLINE CLOSED-LOOP XR-1 EXECUTION SUMMARY ===")
    for arm in arms:
        a = by_arm_summary[arm]
        sps = f"{a['pooled_steps_per_success']:6.1f}" if a["pooled_steps_per_success"] is not None else "   n/a"
        print(
            f"  {arm:22s} | SR={100*a['macro_session_sr']:5.1f}% ({a['session_successes']:2d}/{a['sessions']:2d}) "
            f"| tp={a['macro_throughput_per_hour']:5.2f}/hr (pooled={a['pooled_throughput_per_hour']:5.2f}/hr, {sps} st/S) "
            f"| att={a['total_attempts']:3d} ab={a['total_aborts']:2d} def={a['total_gate_defers']:3d} "
            f"| wall={a['total_wall_sec']:6.1f}s (mon={a['total_monitor_sec']:5.1f}s, {a['monitor_wall_overhead_pct']:4.1f}%)"
        )
    print("\n--- Per-Task Live Session Success Rate & Steps ---")
    for t in tasks:
        u = by_arm_summary["unmonitored"]["by_task"][t]
        g = by_arm_summary["global_timer"]["by_task"][t]
        o = by_arm_summary["ours_blackbox_gated"]["by_task"][t]
        print(
            f"  {t:18s} | Unmon={u['session_successes']}/{u['sessions']} ({u['throughput_per_hour']:5.1f}/hr) "
            f"| G={g['session_successes']}/{g['sessions']} ({g['throughput_per_hour']:5.1f}/hr) "
            f"| Ours={o['session_successes']}/{o['sessions']} ({o['throughput_per_hour']:5.1f}/hr, ab={o['num_aborts']}, def={o['total_gate_defers']})"
        )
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
    parser.add_argument("--num-sessions", type=int, default=8)
    parser.add_argument("--budget-mult", type=float, default=2.0)
    parser.add_argument("--seed-base", type=int, default=3900007)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10086)
    parser.add_argument("--vlm-stride", type=int, default=2)
    parser.add_argument("--gate-delta", type=float, default=0.5)
    parser.add_argument("--max-defer-steps", type=int, default=96)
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
