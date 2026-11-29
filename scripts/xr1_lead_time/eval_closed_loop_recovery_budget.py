"""Step 3A: Exact Closed-Loop Recovery-Gated Budget Evaluation (Test 1 + Test 2).

Evaluates downstream closed-loop deployment gains of abort-and-retry controllers
across ALL 18 XR-1 tasks (360 rollouts) and ALL 6 RLDX-1 tasks (120 rollouts),
combining:

1. **Exact Renewal-Reward Throughput & Wall-Clock Steps per Success:**
   For any strictly causal out-of-fold abort controller ``C``, resetting cleanly
   to a fresh trial on abort yields exact asymptotic throughput
   ``Successes / step = E[Y_C] / E[L_C + R]`` (and ``Successes / hour`` at 20 Hz),
   where ``R`` is optional physical reset overhead (evaluated at ``R = 0`` and
   ``R = 60`` steps = 3.0 s).
2. **Exact Finite-Budget Task Success Probability ``P(Success <= B)``:**
   Computed analytically (zero Monte Carlo variance) via exact 1D dynamic
   programming over wall-clock step budgets ``B in {1.5H, 2.0H, 3.0H, 5.0H}``.
3. **Test-1 + Test-2 Continuous VLM Recovery-Progress Gate (``vlm_logit_delta``):**
   When a Test-1 physical alarm triggers at decision ``i``, checks strictly causal
   ``max_q (logit_q[i] - logit_q[max(0, i - w)])`` from cached ``Qwen3-VL-4B``
   logits. If positive visual progress exceeds ``gate_delta`` and remaining defer
   budget > 0, defers abort so active self-corrections can finish uninterrupted;
   otherwise aborts & retries immediately.
4. **Full Apples-to-Apples Controller & Operating-Point Comparison:**
   Compares ``no_monitor``, ``global_timer``, black-box & white-box SAFE baselines
   (``safe_mlp_proprio``, ``safe_mlp_dit`` / ``safe_mlp_rldx_msat``, exact
   ``stac_single_exact`` on RLDX-1), our black-box Test-1 monitor (ungated), our
   Test-1 + Test-2 ``vlm_logit_delta`` recovery-gated monitor, and simulator Oracle
   across ``alpha in {0.05, 0.10, 0.15, 0.20}`` with paired task-clustered
   bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from . import analyze_recovery_pilot6 as pilot6
from . import eval_cross_vla_rldx1 as xvla
from . import eval_test1_benchmark18 as t1b
from . import eval_vla_failure_baselines_benchmark18 as vbase


CONTROL_HZ = 20.0
STEPS_PER_HOUR = int(CONTROL_HZ * 3600)


def apply_vlm_recovery_gate(
    decision_steps: np.ndarray,
    alarm_score: np.ndarray,
    cutoff: float | None,
    vlm_logit_tracks: dict[str, np.ndarray],
    *,
    lookback_decisions: int = 4,
    gate_delta: float = 1.0,
    max_defer_steps: int = 96,
) -> tuple[int | None, dict]:
    """Strictly causal Test-2 VLM recovery-progress gate on top of a Test-1 alarm.

    At every decision ``i`` where ``alarm_score[i] > cutoff``:
      - Computes causal ``delta_i = max_q (logit_q[i] - logit_q[max(0, i - w)])``.
      - If ``delta_i > gate_delta`` and total deferred env steps since first trigger
        <= ``max_defer_steps``, defers the abort (letting active self-correction
        finish).
      - Otherwise aborts immediately at ``decision_steps[i]``.
    Returns ``(gated_alarm_step, diagnostics)``.
    """
    if cutoff is None:
        return None, {"raw_alarm_step": None, "deferred": False, "defer_steps": 0, "saved_by_gate": False}
    steps = np.asarray(decision_steps, dtype=int)
    scores = np.asarray(alarm_score, dtype=float)
    raw_idx_arr = np.flatnonzero(scores > float(cutoff))
    if raw_idx_arr.size == 0:
        return None, {"raw_alarm_step": None, "deferred": False, "defer_steps": 0, "saved_by_gate": False}

    raw_first_idx = int(raw_idx_arr[0])
    raw_alarm_step = int(steps[raw_first_idx])
    tracks = [np.asarray(v, dtype=np.float32) for v in vlm_logit_tracks.values() if len(v) == len(steps)]
    if not tracks or max_defer_steps <= 0:
        return raw_alarm_step, {
            "raw_alarm_step": raw_alarm_step,
            "deferred": False,
            "defer_steps": 0,
            "saved_by_gate": False,
        }

    mat = np.stack(tracks, axis=0)  # (Q, D)
    defer_start_step: int | None = None
    w = max(1, int(lookback_decisions))

    for i in range(raw_first_idx, len(steps)):
        if not (scores[i] > float(cutoff)):
            # Alarm cleared (e.g., placement verified); reset defer clock.
            defer_start_step = None
            continue
        t_cur = int(steps[i])
        if defer_start_step is None:
            defer_start_step = t_cur
        j = max(0, i - w)
        delta_vlm = float(np.max(mat[:, i] - mat[:, j]))
        elapsed_defer = t_cur - defer_start_step
        if delta_vlm > float(gate_delta) and elapsed_defer < int(max_defer_steps):
            continue
        return t_cur, {
            "raw_alarm_step": raw_alarm_step,
            "deferred": t_cur > raw_alarm_step,
            "defer_steps": t_cur - raw_alarm_step,
            "saved_by_gate": False,
        }

    # Episode ended while gate held off abort!
    return None, {
        "raw_alarm_step": raw_alarm_step,
        "deferred": True,
        "defer_steps": int(steps[-1]) - raw_alarm_step,
        "saved_by_gate": True,
    }


def exact_finite_budget_success_prob(
    outcomes: list[tuple[int, int]],
    budget_steps: int,
    *,
    reset_overhead: int = 0,
    step_granularity: int = 1,
) -> float:
    """Exact analytical ``P(>= 1 success within budget_steps)`` via 1D DP.

    ``outcomes`` is a list of ``(succeeded_0_or_1, attempt_steps)`` tuples for the
    empirical rollout pool of a single task. Zero Monte Carlo noise.
    """
    n = len(outcomes)
    g = max(1, int(step_granularity))
    B = int(budget_steps) // g
    R = max(0, int(reset_overhead))
    if n == 0 or B <= 0:
        return 0.0

    succ_counts = np.zeros(B + 1, dtype=np.float64)
    has_succ = False
    fail_mult: dict[int, float] = {}
    for y, l in outcomes:
        if y == 1:
            sl = (int(l) + g - 1) // g
            if sl <= B:
                succ_counts[sl] += 1.0
                has_succ = True
        else:
            fc = max(1, (int(l) + R + g - 1) // g)
            if fc < B:
                fail_mult[fc] = fail_mult.get(fc, 0.0) + 1.0
    if not has_succ:
        return 0.0

    succ_cdf = np.cumsum(succ_counts)
    inv_n = 1.0 / float(n)
    if not fail_mult:
        return float(succ_cdf[B] * inv_n)

    # Deduplicated fail-cost transitions make DP 10-50x faster with identical exact math
    fc_items = list(fail_mult.items())
    min_fc = min(fail_mult)
    dp = succ_cdf * inv_n
    for b in range(min_fc + 1, B + 1):
        acc = succ_cdf[b]
        for fc, w in fc_items:
            if fc < b:
                acc += w * dp[b - fc]
        dp[b] = acc * inv_n
    return float(dp[B])


def episode_closed_loop_outcome(
    ep: dict | pilot6.EpisodeData,
    abort_step: int | None,
) -> tuple[int, int, bool, bool]:
    """Return ``(effective_success, attempt_steps, false_abort, early_failure_abort)``."""
    success = bool(ep["success"]) if isinstance(ep, dict) else bool(ep.success)
    num_steps = int(ep["num_steps"]) if isinstance(ep, dict) else int(ep.num_steps)
    horizon = int(ep["horizon"]) if isinstance(ep, dict) else int(ep.horizon)
    if success:
        if abort_step is not None and int(abort_step) < num_steps:
            return 0, max(1, int(abort_step)), True, False
        return 1, max(1, num_steps), False, False
    else:
        if abort_step is not None and int(abort_step) < horizon:
            return 0, max(1, int(abort_step)), False, True
        return 0, max(1, horizon), False, False


def evaluate_closed_loop_controller(
    episodes: list[dict],
    alarms: dict[str, int | None],
    *,
    budget_multipliers: tuple[float, ...] = (1.5, 2.0, 3.0, 5.0),
    reset_overhead: int = 0,
) -> dict:
    """Compute exact closed-loop throughput, steps/success, and finite-budget SR."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        by_task[ep["task"]].append(ep)

    task_metrics: dict[str, dict] = {}
    all_fa = 0
    all_succ = 0
    all_fail = 0
    all_warned_fail = 0
    total_eff_succ = 0
    total_steps = 0

    for task in sorted(by_task):
        teps = by_task[task]
        horizon = int(teps[0]["horizon"])
        outcomes: list[tuple[int, int]] = []
        n_s = n_f = n_fa = n_wf = 0
        saved_fracs = []
        for ep in teps:
            eff_s, steps, is_fa, is_wf = episode_closed_loop_outcome(ep, alarms.get(ep["rollout_id"]))
            outcomes.append((eff_s, steps))
            if ep["success"]:
                n_s += 1
                n_fa += int(is_fa)
            else:
                n_f += 1
                n_wf += int(is_wf)
                saved_fracs.append((horizon - steps) / float(horizon))
        eff_sr = float(np.mean([y for y, _ in outcomes]))
        mean_steps = float(np.mean([l + reset_overhead for _, l in outcomes]))
        throughput_per_10k = (10000.0 * eff_sr / mean_steps) if mean_steps > 0 else 0.0
        throughput_per_hr = (STEPS_PER_HOUR * eff_sr / mean_steps) if mean_steps > 0 else 0.0
        steps_per_succ = (mean_steps / eff_sr) if eff_sr > 0 else None

        budget_sr = {}
        for mult in budget_multipliers:
            B = int(round(mult * horizon))
            budget_sr[f"{mult:.1f}H"] = round(
                exact_finite_budget_success_prob(outcomes, B, reset_overhead=reset_overhead), 4
            )

        task_metrics[task] = {
            "horizon": horizon,
            "n_episodes": len(teps),
            "raw_successes": n_s,
            "raw_failures": n_f,
            "false_aborts": n_fa,
            "failures_aborted": n_wf,
            "effective_sr": round(eff_sr, 4),
            "mean_attempt_steps": round(mean_steps, 1),
            "mean_failure_steps_saved_frac": round(float(np.mean(saved_fracs)), 4) if saved_fracs else 0.0,
            "throughput_per_10k_steps": round(throughput_per_10k, 4),
            "throughput_per_hour": round(throughput_per_hr, 2),
            "steps_per_success": round(steps_per_succ, 1) if steps_per_succ is not None else None,
            "budget_sr": budget_sr,
        }
        all_fa += n_fa
        all_succ += n_s
        all_fail += n_f
        all_warned_fail += n_wf
        total_eff_succ += sum(y for y, _ in outcomes)
        total_steps += sum(l + reset_overhead for _, l in outcomes)

    tasks = sorted(task_metrics)
    macro_tp_10k = float(np.mean([task_metrics[t]["throughput_per_10k_steps"] for t in tasks]))
    macro_tp_hr = float(np.mean([task_metrics[t]["throughput_per_hour"] for t in tasks]))
    macro_eff_sr = float(np.mean([task_metrics[t]["effective_sr"] for t in tasks]))
    macro_mean_steps = float(np.mean([task_metrics[t]["mean_attempt_steps"] for t in tasks]))
    macro_budget_sr = {
        f"{mult:.1f}H": round(float(np.mean([task_metrics[t]["budget_sr"][f"{mult:.1f}H"] for t in tasks])), 4)
        for mult in budget_multipliers
    }
    pooled_tp_10k = (10000.0 * total_eff_succ / total_steps) if total_steps > 0 else 0.0
    pooled_steps_per_succ = (total_steps / total_eff_succ) if total_eff_succ > 0 else None

    return {
        "reset_overhead_steps": int(reset_overhead),
        "realized_fpr": round(all_fa / all_succ, 4) if all_succ else 0.0,
        "false_aborts": all_fa,
        "total_successes": all_succ,
        "failure_abort_recall": round(all_warned_fail / all_fail, 4) if all_fail else 0.0,
        "effective_single_trial_sr_macro": round(macro_eff_sr, 4),
        "mean_attempt_steps_macro": round(macro_mean_steps, 1),
        "macro_throughput_per_10k_steps": round(macro_tp_10k, 4),
        "macro_throughput_per_hour": round(macro_tp_hr, 2),
        "pooled_throughput_per_10k_steps": round(pooled_tp_10k, 4),
        "pooled_steps_per_success": round(pooled_steps_per_succ, 1) if pooled_steps_per_succ is not None else None,
        "macro_budget_sr": macro_budget_sr,
        "by_task": task_metrics,
    }


def paired_closed_loop_bootstrap(
    episodes: list[dict],
    alarms_a: dict[str, int | None],
    alarms_b: dict[str, int | None],
    *,
    budget_mult: float = 2.0,
    reset_overhead: int = 0,
    n_boot: int = 400,
    seed: int = 0,
) -> dict:
    """Task-clustered paired bootstrap 95% CIs comparing controller A vs controller B."""
    res_a = evaluate_closed_loop_controller(
        episodes, alarms_a, budget_multipliers=(budget_mult,), reset_overhead=reset_overhead
    )
    res_b = evaluate_closed_loop_controller(
        episodes, alarms_b, budget_multipliers=(budget_mult,), reset_overhead=reset_overhead
    )
    bkey = f"{budget_mult:.1f}H"
    tasks = sorted(res_a["by_task"])

    # Exact per-task paired deltas
    tp_rel_by_task = {}
    tp_abs_by_task = {}
    bsr_by_task = {}
    for t in tasks:
        tpa = res_a["by_task"][t]["throughput_per_10k_steps"]
        tpb = res_b["by_task"][t]["throughput_per_10k_steps"]
        tp_abs_by_task[t] = tpa - tpb
        tp_rel_by_task[t] = ((tpa - tpb) / tpb) if tpb > 0 else 0.0
        bsr_by_task[t] = res_a["by_task"][t]["budget_sr"][bkey] - res_b["by_task"][t]["budget_sr"][bkey]

    rng = np.random.default_rng(seed)
    by_task_eps: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        by_task_eps[ep["task"]].append(ep)

    # Precompute per-episode outcomes for fast hierarchical task+episode bootstrap
    out_a = {t: [episode_closed_loop_outcome(e, alarms_a.get(e["rollout_id"]))[:2] for e in by_task_eps[t]] for t in tasks}
    out_b = {t: [episode_closed_loop_outcome(e, alarms_b.get(e["rollout_id"]))[:2] for e in by_task_eps[t]] for t in tasks}
    horizons = {t: int(by_task_eps[t][0]["horizon"]) for t in tasks}

    draws_tp_rel = np.empty(n_boot, dtype=float)
    draws_bsr = np.empty(n_boot, dtype=float)
    for bi in range(n_boot):
        chosen = rng.choice(tasks, size=len(tasks), replace=True)
        t_tp_rel = []
        t_bsr = []
        for t in chosen:
            m = len(out_a[t])
            idx = rng.integers(0, m, size=m)
            sa = [out_a[t][k] for k in idx]
            sb = [out_b[t][k] for k in idx]
            tpa = 10000.0 * sum(y for y, _ in sa) / max(1, sum(l + reset_overhead for _, l in sa))
            tpb = 10000.0 * sum(y for y, _ in sb) / max(1, sum(l + reset_overhead for _, l in sb))
            if tpb > 0:
                t_tp_rel.append((tpa - tpb) / tpb)
            B = int(round(budget_mult * horizons[t]))
            t_bsr.append(
                exact_finite_budget_success_prob(sa, B, reset_overhead=reset_overhead, step_granularity=96)
                - exact_finite_budget_success_prob(sb, B, reset_overhead=reset_overhead, step_granularity=96)
            )
        draws_tp_rel[bi] = float(np.mean(t_tp_rel)) if t_tp_rel else 0.0
        draws_bsr[bi] = float(np.mean(t_bsr)) if t_bsr else 0.0

    macro_tp_rel = float(np.mean(list(tp_rel_by_task.values())))
    macro_bsr = float(np.mean(list(bsr_by_task.values())))
    return {
        "budget_key": bkey,
        "macro_throughput_rel_gain": round(macro_tp_rel, 4),
        "macro_throughput_rel_ci95": [round(float(np.percentile(draws_tp_rel, 2.5)), 4), round(float(np.percentile(draws_tp_rel, 97.5)), 4)],
        "positive_throughput_tasks": int(sum(v > 1e-6 for v in tp_abs_by_task.values())),
        "total_tasks": len(tasks),
        "macro_budget_sr_gain": round(macro_bsr, 4),
        "macro_budget_sr_ci95": [round(float(np.percentile(draws_bsr, 2.5)), 4), round(float(np.percentile(draws_bsr, 97.5)), 4)],
        "positive_budget_sr_tasks": int(sum(v > 1e-6 for v in bsr_by_task.values())),
        "by_task_tp_rel": {k: round(v, 4) for k, v in tp_rel_by_task.items()},
        "by_task_bsr_gain": {k: round(v, 4) for k, v in bsr_by_task.items()},
    }


def collect_oof_channel_aligned_alarms_with_gate(
    episodes: list[pilot6.EpisodeData],
    vlm_raw_logits: dict[str, dict[str, np.ndarray]],
    *,
    num_folds: int = 5,
    alpha: float = 0.05,
    loss_ref: int = 16,
    lookback_decisions: int = 4,
    gate_deltas: tuple[float, ...] = (0.5, 1.0, 2.0),
    max_defer_steps: int = 96,
) -> dict[str, dict[str, int | None]]:
    """5-fold out-of-fold split-conformal alarms for ``global_timer``, ``stage_clock``,
    ``full_physical``, and ``full_physical + Test-2 vlm_logit_delta recovery gate``."""
    groups: dict[tuple[bool, str], list[pilot6.EpisodeData]] = defaultdict(list)
    for ep in episodes:
        groups[(ep.success, ep.task)].append(ep)
    folds: list[list[pilot6.EpisodeData]] = [[] for _ in range(num_folds)]
    offset = 0
    for key in sorted(groups):
        for ep in pilot6._hash_order(groups[key], "fold"):
            folds[offset % num_folds].append(ep)
            offset += 1

    arms = ("global_timer", "stage_clock", "global_plus_phys", "full_physical")
    oof: dict[str, dict[str, int | None]] = {a: {} for a in arms}
    for gd in gate_deltas:
        oof[f"full_physical__vlm_gate_d{gd:.1f}"] = {}
        oof[f"global_plus_phys__vlm_gate_d{gd:.1f}"] = {}

    gate_stats: dict[str, dict[str, int]] = {
        f"d{gd:.1f}": {"succ_saved": 0, "succ_still_fa": 0, "fail_deferred": 0, "fail_missed_by_gate": 0}
        for gd in gate_deltas
    }

    for fold_idx, held in enumerate(folds):
        held_ids = {e.rollout_id for e in held}
        train_succ = pilot6._hash_order(
            [e for e in episodes if e.success and e.rollout_id not in held_ids],
            f"cal_al/{fold_idx}",
        )
        n_total = len(train_succ)
        n_cal = min(n_total - 5, max(19, math.ceil(n_total * 2 / 3))) if n_total >= 25 else max(1, n_total // 2)
        cal_pool = train_succ[:n_cal]
        fit_pool = train_succ[n_cal:]
        params = t1b._fit_aligned_universal_params(fit_pool, alpha=alpha, loss_ref=loss_ref, use_task_stage=False)
        cutoffs = {
            arm: pilot6._conformal_threshold(
                [float(np.max(t1b._aligned_channel_scores(ep, params)[arm])) for ep in cal_pool],
                alpha=alpha,
            )
            for arm in arms
        }

        for ep in held:
            sc = t1b._aligned_channel_scores(ep, params)
            for arm in arms:
                oof[arm][ep.rollout_id] = pilot6._alarm_step(ep.decision_steps, sc[arm], cutoffs[arm])
            v_tracks = vlm_raw_logits.get(ep.rollout_id, {})
            for gd in gate_deltas:
                gated_fp, diag = apply_vlm_recovery_gate(
                    ep.decision_steps,
                    sc["full_physical"],
                    cutoffs["full_physical"],
                    v_tracks,
                    lookback_decisions=lookback_decisions,
                    gate_delta=gd,
                    max_defer_steps=max_defer_steps,
                )
                oof[f"full_physical__vlm_gate_d{gd:.1f}"][ep.rollout_id] = gated_fp
                gated_gp, _ = apply_vlm_recovery_gate(
                    ep.decision_steps,
                    sc["global_plus_phys"],
                    cutoffs["global_plus_phys"],
                    v_tracks,
                    lookback_decisions=lookback_decisions,
                    gate_delta=gd,
                    max_defer_steps=max_defer_steps,
                )
                oof[f"global_plus_phys__vlm_gate_d{gd:.1f}"][ep.rollout_id] = gated_gp

                st = gate_stats[f"d{gd:.1f}"]
                if diag["raw_alarm_step"] is not None:
                    if ep.success:
                        if gated_fp is None:
                            st["succ_saved"] += 1
                        else:
                            st["succ_still_fa"] += 1
                    else:
                        if gated_fp is None:
                            st["fail_missed_by_gate"] += 1
                        elif diag["deferred"]:
                            st["fail_deferred"] += 1

    return {"alarms": oof, "gate_stats": gate_stats}


def _collect_oof_safe_mlp_alarms(
    X_all: np.ndarray,
    episodes: list[dict],
    *,
    alphas: tuple[float, ...],
    num_folds: int = 5,
    epochs: int = 35,
    device=None,
) -> dict[float, dict[str, dict[str, int | None]]]:
    """5-fold out-of-fold SafeMLP alarms (raw & +G_al) across multiple alpha levels."""
    folds = vbase._stratified_folds(episodes, num_folds=num_folds)
    out = {a: {"raw": {}, "aligned_with_G": {}} for a in alphas}
    for fold_idx, held in enumerate(folds):
        held_ids = {e["rollout_id"] for e in held}
        train_all = [e for e in episodes if e["rollout_id"] not in held_ids]
        train_succ = vbase._hash_order_dicts([e for e in train_all if e["success"]], f"cl_safe/f{fold_idx}")
        train_fail = vbase._hash_order_dicts([e for e in train_all if not e["success"]], f"cl_safe_f/f{fold_idx}")
        n_s = len(train_succ)
        n_cal = min(n_s - 5, max(19, math.ceil(n_s * 2 / 3))) if n_s >= 25 else max(1, n_s // 2)
        cal_succ = train_succ[:n_cal]
        fit_succ = train_succ[n_cal:]
        fit_sup = fit_succ + train_fail
        eval_eps = cal_succ + held
        f_tr, e_tr = vbase._fit_predict_safe_model(
            X_all, fit_sup, eval_eps, model_type="mlp", epochs=epochs, seed=fold_idx, device=device
        )
        fit_ag = {e["rollout_id"]: vbase.aggregate_scores(f_tr[e["rollout_id"]], "running_max") for e in fit_succ}
        ev_ag = {e["rollout_id"]: vbase.aggregate_scores(e_tr[e["rollout_id"]], "running_max") for e in eval_eps}
        ep_fracs = [float(e["num_steps"]) / float(e["horizon"]) for e in fit_succ]
        fit_b_max = [float(np.max(fit_ag[e["rollout_id"]])) for e in fit_succ]
        for a in alphas:
            g_q = t1b._quantile_upper(ep_fracs, 1.0 - a) if ep_fracs else 1.0
            b_off = t1b._quantile_upper(fit_b_max, 1.0 - a) if fit_b_max else 0.0
            cal_raw = [float(np.max(ev_ag[e["rollout_id"]])) for e in cal_succ]
            cal_al = [
                float(
                    np.max(
                        np.maximum(
                            np.asarray(e["decision_steps"], dtype=float) / float(e["horizon"]) - g_q + 1.0 / float(e["horizon"]),
                            ev_ag[e["rollout_id"]] - b_off,
                        )
                    )
                )
                for e in cal_succ
            ]
            tau_raw = pilot6._conformal_threshold(cal_raw, alpha=a)
            tau_al = pilot6._conformal_threshold(cal_al, alpha=a)
            for ep in held:
                rid = ep["rollout_id"]
                ds = np.asarray(ep["decision_steps"], dtype=int)
                h = float(ep["horizon"])
                g_c = ds.astype(float) / h - g_q + 1.0 / h
                sc = ev_ag[rid]
                out[a]["raw"][rid] = pilot6._alarm_step(ds, sc, tau_raw)
                out[a]["aligned_with_G"][rid] = pilot6._alarm_step(ds, np.maximum(g_c, sc - b_off), tau_al)
    return out


def _collect_oof_stac_alarms(
    raw_stac_by_rid: dict[str, np.ndarray],
    episodes: list[dict],
    *,
    agg: str,
    alphas: tuple[float, ...],
    num_folds: int = 5,
) -> dict[float, dict[str, dict[str, int | None]]]:
    folds = vbase._stratified_folds(episodes, num_folds=num_folds)
    ag_all = {rid: vbase.aggregate_scores(v, agg) for rid, v in raw_stac_by_rid.items()}
    out = {a: {"raw": {}, "aligned_with_G": {}} for a in alphas}
    for fold_idx, held in enumerate(folds):
        held_ids = {e["rollout_id"] for e in held}
        train_succ = vbase._hash_order_dicts(
            [e for e in episodes if e["success"] and e["rollout_id"] not in held_ids], f"cl_stac/f{fold_idx}"
        )
        n_s = len(train_succ)
        n_cal = min(n_s - 5, max(19, math.ceil(n_s * 2 / 3))) if n_s >= 25 else max(1, n_s // 2)
        cal_succ = train_succ[:n_cal]
        fit_succ = train_succ[n_cal:]
        ep_fracs = [float(e["num_steps"]) / float(e["horizon"]) for e in fit_succ]
        fit_b_max = [float(np.max(ag_all[e["rollout_id"]])) for e in fit_succ]
        for a in alphas:
            g_q = t1b._quantile_upper(ep_fracs, 1.0 - a) if ep_fracs else 1.0
            b_off = t1b._quantile_upper(fit_b_max, 1.0 - a) if fit_b_max else 0.0
            cal_raw = [float(np.max(ag_all[e["rollout_id"]])) for e in cal_succ]
            cal_al = [
                float(
                    np.max(
                        np.maximum(
                            np.asarray(e["decision_steps"], dtype=float) / float(e["horizon"]) - g_q + 1.0 / float(e["horizon"]),
                            ag_all[e["rollout_id"]] - b_off,
                        )
                    )
                )
                for e in cal_succ
            ]
            tau_raw = pilot6._conformal_threshold(cal_raw, alpha=a)
            tau_al = pilot6._conformal_threshold(cal_al, alpha=a)
            for ep in held:
                rid = ep["rollout_id"]
                ds = np.asarray(ep["decision_steps"], dtype=int)
                h = float(ep["horizon"])
                g_c = ds.astype(float) / h - g_q + 1.0 / h
                sc = ag_all[rid]
                out[a]["raw"][rid] = pilot6._alarm_step(ds, sc, tau_raw)
                out[a]["aligned_with_G"][rid] = pilot6._alarm_step(ds, np.maximum(g_c, sc - b_off), tau_al)
    return out


def run_closed_loop_budget_study(
    *,
    xr1_features_dir: Path,
    xr1_vlm_zs_dir: Path,
    rldx_features_dir: Path | None,
    rldx_vlm_llm_lora_dir: Path | None,
    rldx_raw_runs: list[Path] | None,
    output_dir: Path,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    gate_deltas: tuple[float, ...] = (0.5, 1.0, 2.0),
    reset_overheads: tuple[int, ...] = (0, 60),
    grasp_epochs: int = 100,
    safe_epochs: int = 35,
    num_folds: int = 5,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")

    import torch
    from . import eval_perception_floor as pfloor

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==================================================================
    # PART A: XR-1 ALL 18 TASKS (360 ROLLOUTS, 193S / 167F)
    # ==================================================================
    xr1_idx = json.loads((xr1_features_dir / "perception_index.json").read_text())
    xr1_arr = dict(np.load(xr1_features_dir / "perception_features.npz"))
    xr1_eps = xr1_idx["episodes"]
    v_idx, v_arr = t1b._load_vlm_bundle(xr1_vlm_zs_dir)

    print(f"Step 3A Closed-Loop Recovery-Gated Budget Eval ({device}): XR-1={len(xr1_eps)} eps (18 tasks)")

    # Out-of-task (LOTO) black-box grasp predictions across all 18 XR-1 tasks (zero target-task labels!)
    X_xr1_inv = xvla.build_policy_invariant_matrix(xr1_arr, xr1_eps, include_wrist=False)
    X_xr1_dit = np.concatenate([xr1_arr["dit_last"].astype(np.float32), xr1_arr["dit_mean"].astype(np.float32)], axis=1)
    xr1_loto_grasp: dict[str, np.ndarray] = {}
    all_xr1_tasks = sorted({e["task"] for e in xr1_eps})
    for held_task in all_xr1_tasks:
        sub_tr = [e for e in xr1_eps if e["task"] != held_task]
        sub_ev = [e for e in xr1_eps if e["task"] == held_task]
        Xs_tr = np.concatenate([X_xr1_inv[e["start_row"] : e["end_row"]] for e in sub_tr], axis=0)
        ys_tr = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in sub_tr])
        Xs_ev = np.concatenate([X_xr1_inv[e["start_row"] : e["end_row"]] for e in sub_ev], axis=0)
        ps_tr, ps_ev = pfloor.fit_predict_probe(
            Xs_tr, ys_tr, Xs_ev, device=device, hidden_dim=128, epochs=grasp_epochs, seed=0
        )
        th, _ = xvla._best_f1_threshold(ys_tr, ps_tr)
        c = 0
        for ep in sub_ev:
            ln = ep["end_row"] - ep["start_row"]
            xr1_loto_grasp[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                ps_ev[c : c + ln], th, replan_steps=int(ep.get("replan_steps") or 16)
            )
            c += ln

    pt_xr1, bt_xr1, raw_ld_xr1 = t1b._build_vlm_tracks(xr1_eps, v_idx, v_arr, xr1_loto_grasp)
    xr1_blackbox_gv = xvla._build_monitor_episodes(
        xr1_eps, xr1_loto_grasp, v_idx, pt_xr1, bt_xr1,
        stage_mode="grasp_and_vlm", phys_mode="hard_binary", vlm_variant="raw",
    )
    xr1_blackbox_g = xvla._build_monitor_episodes(
        xr1_eps, xr1_loto_grasp, v_idx, pt_xr1, bt_xr1,
        stage_mode="grasp_only", phys_mode="hard_binary", vlm_variant="raw",
    )
    xr1_oracle_eps = []
    for ep in xr1_eps:
        row_like = {"rollout_id": ep["rollout_id"], "task_name": ep["task"], "environment_seed": ep["seed"],
                    "failed": not bool(ep["success"]), "rollout_horizon": ep["horizon"], "num_environment_steps": ep["num_steps"]}
        trace_like = {"recovery_observations": ep["recovery_observations"],
                      "inference_records": [{"environment_step": int(st), "subtask_id": str(sg)} for st, sg in zip(ep["decision_steps"], ep["decision_stages"])],
                      "segments": ep.get("segments", [])}
        xr1_oracle_eps.append(pilot6.extract_episode(row_like, trace_like))

    # Supervised SAFE baselines across all alpha levels
    safe_prop_alarms = _collect_oof_safe_mlp_alarms(
        X_xr1_inv, xr1_eps, alphas=alphas, num_folds=num_folds, epochs=safe_epochs, device=device
    )
    safe_dit_alarms = _collect_oof_safe_mlp_alarms(
        X_xr1_dit, xr1_eps, alphas=alphas, num_folds=num_folds, epochs=safe_epochs, device=device
    )

    no_mon = {e["rollout_id"]: None for e in xr1_eps}
    xr1_results: dict[str, dict] = {}
    for R in reset_overheads:
        r_key = f"reset_{R}steps"
        xr1_results[r_key] = {
            "no_monitor": evaluate_closed_loop_controller(xr1_eps, no_mon, reset_overhead=R),
            "by_alpha": {},
        }
        r_alphas = alphas if R == 0 else tuple(a for a in alphas if a <= 0.101)
        for a in r_alphas:
            a_key = f"alpha_{a:.2f}"
            print(f"  [XR-1 {r_key} {a_key}] evaluating controllers & CIs... ({time.time() - t0:.1f}s)", flush=True)
            gv_oof = collect_oof_channel_aligned_alarms_with_gate(
                xr1_blackbox_gv, raw_ld_xr1, num_folds=num_folds, alpha=a,
                lookback_decisions=4, gate_deltas=gate_deltas, max_defer_steps=96,
            )
            g_oof = collect_oof_channel_aligned_alarms_with_gate(
                xr1_blackbox_g, raw_ld_xr1, num_folds=num_folds, alpha=a,
                lookback_decisions=4, gate_deltas=gate_deltas, max_defer_steps=96,
            )
            or_oof = collect_oof_channel_aligned_alarms_with_gate(
                xr1_oracle_eps, raw_ld_xr1, num_folds=num_folds, alpha=a,
                lookback_decisions=4, gate_deltas=gate_deltas, max_defer_steps=96,
            )

            controllers = {
                "global_timer": gv_oof["alarms"]["global_timer"],
                "safe_mlp_proprio__raw": safe_prop_alarms[a]["raw"],
                "safe_mlp_proprio__aligned": safe_prop_alarms[a]["aligned_with_G"],
                "safe_mlp_dit__raw": safe_dit_alarms[a]["raw"],
                "safe_mlp_dit__aligned": safe_dit_alarms[a]["aligned_with_G"],
                "ours_blackbox_gv__ungated": gv_oof["alarms"]["full_physical"],
                "ours_blackbox_grasp__ungated": g_oof["alarms"]["full_physical"],
                "oracle_full__ungated": or_oof["alarms"]["full_physical"],
            }
            for gd in gate_deltas:
                controllers[f"ours_blackbox_gv__vlm_gate_d{gd:.1f}"] = gv_oof["alarms"][f"full_physical__vlm_gate_d{gd:.1f}"]
                controllers[f"ours_blackbox_grasp__vlm_gate_d{gd:.1f}"] = g_oof["alarms"][f"full_physical__vlm_gate_d{gd:.1f}"]
                controllers[f"oracle_full__vlm_gate_d{gd:.1f}"] = or_oof["alarms"][f"full_physical__vlm_gate_d{gd:.1f}"]

            c_eval = {
                cname: evaluate_closed_loop_controller(xr1_eps, calarms, reset_overhead=R)
                for cname, calarms in controllers.items()
            }
            paired_vs_none = {
                cname: paired_closed_loop_bootstrap(xr1_eps, calarms, no_mon, budget_mult=2.0, reset_overhead=R)
                for cname, calarms in controllers.items()
            }
            paired_vs_G = {
                cname: paired_closed_loop_bootstrap(xr1_eps, calarms, controllers["global_timer"], budget_mult=2.0, reset_overhead=R)
                for cname, calarms in controllers.items()
                if cname != "global_timer"
            }
            xr1_results[r_key]["by_alpha"][a_key] = {
                "controllers": c_eval,
                "paired_vs_no_monitor": paired_vs_none,
                "paired_vs_global_timer": paired_vs_G,
                "gate_stats_gv": gv_oof["gate_stats"],
                "gate_stats_grasp": g_oof["gate_stats"],
                "gate_stats_oracle": or_oof["gate_stats"],
            }

    # ==================================================================
    # PART B: RLDX-1 ALL 6 TASKS (120 ROLLOUTS, 46S / 74F) — ZERO RLDX TRAINING!
    # ==================================================================
    rldx_results = None
    if rldx_features_dir is not None and rldx_vlm_llm_lora_dir is not None:
        rldx_idx = json.loads((rldx_features_dir / "perception_index.json").read_text())
        rldx_arr = dict(np.load(rldx_features_dir / "perception_features.npz"))
        rldx_eps = rldx_idx["episodes"]
        rv_idx, rv_arr = t1b._load_vlm_bundle(rldx_vlm_llm_lora_dir)

        xr1_train_set = set(pilot6.BENCHMARK18_TRAIN_TASKS)
        xr1_tr_eps = [e for e in xr1_eps if e["task"] in xr1_train_set]
        X_rldx_inv = xvla.build_policy_invariant_matrix(rldx_arr, rldx_eps, include_wrist=False)
        X_rldx_msat = np.concatenate([rldx_arr["dit_last"].astype(np.float32), rldx_arr["dit_mean"].astype(np.float32)], axis=1)
        X_tr_g = np.concatenate([X_xr1_inv[e["start_row"] : e["end_row"]] for e in xr1_tr_eps], axis=0)
        y_tr_g = np.concatenate([xvla.any_grasp_label_generic(e)[0] for e in xr1_tr_eps])
        p_tr, p_ev = pfloor.fit_predict_probe(
            X_tr_g, y_tr_g, X_rldx_inv, device=device, hidden_dim=128, epochs=grasp_epochs, seed=0
        )
        th_r, _ = xvla._best_f1_threshold(y_tr_g, p_tr)
        rldx_grasp = {}
        c = 0
        for ep in rldx_eps:
            ln = ep["end_row"] - ep["start_row"]
            rldx_grasp[ep["rollout_id"]] = xvla.causal_smooth_and_threshold_physical(
                p_ev[c : c + ln], th_r, replan_steps=int(ep.get("replan_steps") or 8)
            )
            c += ln

        rpt, rbt, r_raw_ld = t1b._build_vlm_tracks(rldx_eps, rv_idx, rv_arr, rldx_grasp)
        rldx_mon_g = xvla._build_monitor_episodes(
            rldx_eps, rldx_grasp, rv_idx, rpt, rbt,
            stage_mode="grasp_only", phys_mode="hard_binary", vlm_variant="raw",
        )
        rldx_safe_msat = _collect_oof_safe_mlp_alarms(
            X_rldx_msat, rldx_eps, alphas=alphas, num_folds=num_folds, epochs=safe_epochs, device=device
        )
        stac_exact = vbase.load_raw_stac_scores(rldx_raw_runs, rldx_eps, exec_horizon=8)
        stac_mean_al = (
            _collect_oof_stac_alarms(stac_exact, rldx_eps, agg="running_mean", alphas=alphas, num_folds=num_folds)
            if len(stac_exact) == len(rldx_eps)
            else None
        )
        stac_cum_al = (
            _collect_oof_stac_alarms(stac_exact, rldx_eps, agg="cumulative_sum", alphas=alphas, num_folds=num_folds)
            if len(stac_exact) == len(rldx_eps)
            else None
        )

        no_mon_r = {e["rollout_id"]: None for e in rldx_eps}
        rldx_results = {}
        for R in reset_overheads:
            r_key = f"reset_{R}steps"
            rldx_results[r_key] = {
                "no_monitor": evaluate_closed_loop_controller(rldx_eps, no_mon_r, reset_overhead=R),
                "by_alpha": {},
            }
            r_alphas = alphas if R == 0 else tuple(a for a in alphas if a <= 0.101)
            for a in r_alphas:
                a_key = f"alpha_{a:.2f}"
                print(f"  [RLDX-1 {r_key} {a_key}] evaluating controllers & CIs... ({time.time() - t0:.1f}s)", flush=True)
                ro = collect_oof_channel_aligned_alarms_with_gate(
                    rldx_mon_g, r_raw_ld, num_folds=num_folds, alpha=a,
                    lookback_decisions=8, gate_deltas=gate_deltas, max_defer_steps=96,
                )
                ctrls = {
                    "global_timer": ro["alarms"]["global_timer"],
                    "safe_mlp_rldx_msat__raw": rldx_safe_msat[a]["raw"],
                    "safe_mlp_rldx_msat__aligned": rldx_safe_msat[a]["aligned_with_G"],
                    "ours_xr1_zeroshot_llm_lora10__ungated": ro["alarms"]["full_physical"],
                }
                if stac_mean_al is not None:
                    ctrls["stac_single_exact_mean__raw"] = stac_mean_al[a]["raw"]
                if stac_cum_al is not None:
                    ctrls["stac_single_exact_cum__raw"] = stac_cum_al[a]["raw"]
                for gd in gate_deltas:
                    ctrls[f"ours_xr1_zeroshot_llm_lora10__vlm_gate_d{gd:.1f}"] = ro["alarms"][f"full_physical__vlm_gate_d{gd:.1f}"]

                rldx_results[r_key]["by_alpha"][a_key] = {
                    "controllers": {k: evaluate_closed_loop_controller(rldx_eps, v, reset_overhead=R) for k, v in ctrls.items()},
                    "paired_vs_no_monitor": {k: paired_closed_loop_bootstrap(rldx_eps, v, no_mon_r, budget_mult=2.0, reset_overhead=R) for k, v in ctrls.items()},
                    "paired_vs_global_timer": {k: paired_closed_loop_bootstrap(rldx_eps, v, ctrls["global_timer"], budget_mult=2.0, reset_overhead=R) for k, v in ctrls.items() if k != "global_timer"},
                    "gate_stats": ro["gate_stats"],
                }

    payload = {
        "schema_version": 1,
        "elapsed_sec": round(time.time() - t0, 1),
        "xr1_all18": xr1_results,
        "rldx1_6tasks": rldx_results,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "out"
        staged.mkdir()
        (staged / "closed_loop_recovery_budget.json").write_text(json.dumps(payload, indent=2) + "\n")
        staged.rename(output_dir)

    _print_summary(payload)
    return payload


def _print_block(title: str, block: dict, show_alphas: tuple[str, ...]) -> None:
    print(f"\n=== {title} ===")
    nm = block["no_monitor"]
    print(
        f"  {'no_monitor (unmonitored)':42s} FPR= 0.0% | tp={nm['macro_throughput_per_hour']:5.2f}/hr "
        f"({nm['pooled_steps_per_success']:6.1f} steps/S) | "
        f"B=1.5H:{100*nm['macro_budget_sr']['1.5H']:5.1f}%  2.0H:{100*nm['macro_budget_sr']['2.0H']:5.1f}%  3.0H:{100*nm['macro_budget_sr']['3.0H']:5.1f}%"
    )
    for ak in show_alphas:
        if ak not in block["by_alpha"]:
            continue
        ab = block["by_alpha"][ak]
        print(f"  -- {ak} --")
        for cname, m in ab["controllers"].items():
            pn = ab["paired_vs_no_monitor"][cname]
            pg = ab["paired_vs_global_timer"].get(cname)
            vs_g_s = (
                f"vsG_tp={100*pg['macro_throughput_rel_gain']:+5.1f}% [{100*pg['macro_throughput_rel_ci95'][0]:+5.1f},{100*pg['macro_throughput_rel_ci95'][1]:+5.1f}]"
                if pg is not None
                else "baseline G"
            )
            print(
                f"  {cname:42s} FPR={100*m['realized_fpr']:4.1f}% | tp={m['macro_throughput_per_hour']:5.2f}/hr "
                f"(vs0={100*pn['macro_throughput_rel_gain']:+5.1f}% [{100*pn['macro_throughput_rel_ci95'][0]:+5.1f},{100*pn['macro_throughput_rel_ci95'][1]:+5.1f}]) | "
                f"2H={100*m['macro_budget_sr']['2.0H']:5.1f}% ({100*pn['macro_budget_sr_gain']:+4.1f}pp) | {vs_g_s}"
            )
        if "gate_stats_gv" in ab:
            print(f"    gate_stats (blackbox gv): {ab['gate_stats_gv']}")
        elif "gate_stats" in ab:
            print(f"    gate_stats: {ab['gate_stats']}")


def _print_summary(payload: dict) -> None:
    _print_block("XR-1 ALL-18 CLOSED-LOOP BUDGET (reset_overhead=0 steps)", payload["xr1_all18"]["reset_0steps"], ("alpha_0.05", "alpha_0.10", "alpha_0.15", "alpha_0.20"))
    if "reset_60steps" in payload["xr1_all18"]:
        _print_block("XR-1 ALL-18 CLOSED-LOOP BUDGET (reset_overhead=60 steps = 3.0s)", payload["xr1_all18"]["reset_60steps"], ("alpha_0.05", "alpha_0.10"))
    if payload.get("rldx1_6tasks"):
        _print_block("RLDX-1 6-TASK CLOSED-LOOP BUDGET (reset_overhead=0 steps, ZERO RLDX training)", payload["rldx1_6tasks"]["reset_0steps"], ("alpha_0.10", "alpha_0.15", "alpha_0.20"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xr1-features", type=Path, required=True)
    parser.add_argument("--xr1-vlm-zs", type=Path, required=True)
    parser.add_argument("--rldx-features", type=Path, default=None)
    parser.add_argument("--rldx-vlm-llm-lora", type=Path, default=None)
    parser.add_argument("--rldx-raw-runs", type=Path, nargs="*", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grasp-epochs", type=int, default=100)
    parser.add_argument("--safe-epochs", type=int, default=35)
    parser.add_argument("--num-folds", type=int, default=5)
    args = parser.parse_args(argv)
    run_closed_loop_budget_study(
        xr1_features_dir=args.xr1_features,
        xr1_vlm_zs_dir=args.xr1_vlm_zs,
        rldx_features_dir=args.rldx_features,
        rldx_vlm_llm_lora_dir=args.rldx_vlm_llm_lora,
        rldx_raw_runs=args.rldx_raw_runs,
        output_dir=args.output,
        grasp_epochs=args.grasp_epochs,
        safe_epochs=args.safe_epochs,
        num_folds=args.num_folds,
    )


if __name__ == "__main__":
    main()
